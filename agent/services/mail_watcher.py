"""Email intake: invoices that arrive as e-mail attachments (spec requirement 1, design + optional run).

The spec asks for the DESIGN of mailbox monitoring and allows the monitor to read files from the
file system instead. This module is that design, implemented and switched off by default
(MAIL_ENABLED=false). docs/EMAIL_INTAKE_DESIGN.md explains the production version (Microsoft Graph /
Gmail push notifications, object storage, a queue).

How it works when enabled
  1. Every MAIL_POLL_SECONDS it opens the mailbox over IMAPS (port 993, TLS) with a dedicated,
     read-only service account (credentials only in .env).
  2. It searches UNSEEN messages and walks their MIME parts.
  3. Each attachment with an invoice extension (.pdf .docx .png .jpg .jpeg .tif .tiff) and under
     MAIL_MAX_ATTACHMENT_MB is saved into the incoming folder: written as a hidden ".part" file first
     and renamed when complete, so the folder watcher never reads half a file. File names are
     sanitised (no paths, no odd characters) and prefixed with the message date and UID.
  4. The message is marked as seen, so it is not imported twice. The checksum check in the monitor
     agent catches the same invoice sent twice in different e-mails.
  5. From there the normal pipeline takes over: the email is just another way to fill data/incoming.
"""
from __future__ import annotations

import email
import imaplib
import logging
import re
import threading
from datetime import datetime, timezone
from email.message import Message
from email.utils import parsedate_to_datetime
from pathlib import Path

from config.settings import get_settings

log = logging.getLogger(__name__)
INVOICE_EXTENSIONS = {".pdf", ".docx", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def safe_filename(name: str) -> str:
    base = Path(name.replace("\\", "/")).name  # never a path from the sender
    cleaned = SAFE_NAME.sub("_", base).strip("._") or "attachment"
    return cleaned[:120]


def save_attachments(raw_message: bytes, folder: str | Path, uid: str = "0",
                     max_bytes: int | None = None) -> list[Path]:
    """Save the invoice attachments of one RFC 822 message. Returns the saved paths."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    limit = max_bytes if max_bytes is not None else int(get_settings().mail_max_attachment_mb * 1024 * 1024)
    msg: Message = email.message_from_bytes(raw_message)
    try:
        stamp = parsedate_to_datetime(msg.get("Date")).astimezone(timezone.utc).strftime("%Y%m%d-%H%M%S")
    except (TypeError, ValueError):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    saved: list[Path] = []
    for part in msg.walk():
        filename = part.get_filename()
        if not filename or part.get_content_maintype() == "multipart":
            continue
        name = safe_filename(filename)
        if Path(name).suffix.lower() not in INVOICE_EXTENSIONS:
            log.info("mail %s: skipping attachment %s (not an invoice format)", uid, name)
            continue
        payload = part.get_payload(decode=True) or b""
        if not payload or len(payload) > limit:
            log.warning("mail %s: skipping attachment %s (%d bytes)", uid, name, len(payload))
            continue
        target = folder / f"{stamp}_mail{uid}_{name}"
        temp = folder / f".{target.name}.part"   # hidden: the folder watcher ignores it
        temp.write_bytes(payload)
        temp.replace(target)                     # atomic rename: the watcher only ever sees whole files
        saved.append(target)
        log.info("mail %s from %s: saved %s", uid, msg.get("From", "?"), target.name)
    return saved


class MailWatcher(threading.Thread):
    """Polls the mailbox in a background thread (started by app.py only when MAIL_ENABLED=true)."""

    def __init__(self) -> None:
        super().__init__(name="mail-watcher", daemon=True)
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def poll_once(self) -> int:
        settings = get_settings()
        count = 0
        with imaplib.IMAP4_SSL(settings.mail_imap_host, settings.mail_imap_port) as box:
            box.login(settings.mail_username, settings.mail_password)
            box.select(settings.mail_folder)
            status, data = box.uid("search", None, "UNSEEN")
            if status != "OK":
                return 0
            for uid in (data[0] or b"").split():
                status, fetched = box.uid("fetch", uid, "(RFC822)")
                if status != "OK" or not fetched or not isinstance(fetched[0], tuple):
                    continue
                count += len(save_attachments(fetched[0][1], settings.incoming_dir, uid.decode()))
                box.uid("store", uid, "+FLAGS", "(\\Seen)")
        return count

    def run(self) -> None:
        settings = get_settings()
        log.info("watching mailbox %s/%s every %.0fs", settings.mail_imap_host, settings.mail_folder,
                 settings.mail_poll_seconds)
        while not self._stop.is_set():
            try:
                saved = self.poll_once()
                if saved:
                    log.info("mail intake saved %d attachment(s) to the incoming folder", saved)
            except Exception as exc:  # noqa: BLE001  (a mail outage must not stop the agent)
                log.warning("mailbox poll failed: %s", exc)
            self._stop.wait(settings.mail_poll_seconds)
