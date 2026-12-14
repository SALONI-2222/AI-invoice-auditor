# Email intake: design

The spec asks for the **design** of mailbox monitoring and allows the Invoice-Monitor agent to read files from the file system instead. The running system uses the watched folder `data/incoming`. This document describes how invoices get from a mailbox into that folder, in this build and in production.

## Principle

Email is only another way to fill the intake. Everything after the file lands (checksum, extraction, translation, validation, reporting) is the same pipeline. Keeping the mailbox code out of the agents means a new channel (an upload page, SFTP, S3) never touches them.

## This build: IMAP polling (`agent/services/mail_watcher.py`, off by default)

```
mailbox (IMAPS 993) ──► MailWatcher thread ──► data/incoming/<date>_mail<uid>_<name>.pdf ──► folder watcher ──► pipeline
```

1. Every `MAIL_POLL_SECONDS` (60) the agent opens the mailbox over **TLS** with a dedicated service account. The credentials are only in `.env` (`MAIL_IMAP_HOST`, `MAIL_USERNAME`, `MAIL_PASSWORD`).
2. It searches **unseen** messages and walks their MIME parts.
3. It keeps attachments with an invoice extension (`.pdf .docx .png .jpg .jpeg .tif .tiff`) that are smaller than `MAIL_MAX_ATTACHMENT_MB`. Other files (for example `.exe`, `.zip`) are skipped and logged.
4. File names are sanitised: no folders, no unusual characters, at most 120 characters, prefixed with the message date and UID so two vendors' `invoice.pdf` never collide.
5. Each attachment is written as a hidden `.part` file and renamed when complete. The folder watcher ignores hidden files, so it never reads half a file.
6. The message is marked **seen**, so it is not imported twice. If the same invoice arrives in two e-mails, the monitor's checksum check marks the second one as a duplicate.
7. A mailbox outage is logged and retried at the next poll; it never stops the agent.

Turn it on with `MAIL_ENABLED=true` and the three `MAIL_*` settings, then `docker compose up -d --force-recreate agent`.

## Production design

| Concern | Choice |
|---|---|
| Mail access | Microsoft Graph (Exchange Online) or the Gmail API with OAuth 2.0 client credentials, scoped to one shared mailbox, read-only plus "mark as read". No passwords. |
| Trigger | Push notifications (Graph change notifications / Gmail Pub/Sub) instead of polling, with a periodic sweep as a safety net. |
| Storage | Attachments go to object storage (S3) with server-side encryption, never into the database. The database stores the object key and the checksum. |
| Hand-off | An event per attachment on a queue (SQS); several agent workers consume it. This replaces the single folder watcher and lets processing scale horizontally. |
| Security | Malware scan of attachments before processing; allow-list of sender domains per vendor; size and type limits; quarantine folder for rejected mail. |
| Traceability | Message id, sender, subject and received time stored with the invoice row, so an auditor can trace an invoice back to the e-mail it came in. |
| Replies | Optional acknowledgement or "needs correction" e-mail to the vendor after the audit, sent from a separate outbound service. |

## Why not read the mailbox from inside an agent?

- The agents would need mail credentials, widening what a compromised agent could reach.
- Mail protocols are slow and flaky; the pipeline would inherit their failures.
- A file-based hand-off is easy to test, replay and audit: the same file always gives the same checksum.
