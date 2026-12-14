from rag.graph import build_rag_graph
from workflow import build_graph, route_after_monitor, route_entry


def test_entry_routing():
    assert route_entry({"mode": "process"}) == "monitor"
    assert route_entry({"mode": "revalidate"}) == "load_for_revalidation"


def test_monitor_routes_by_file_type():
    assert route_after_monitor({"file_type": "pdf"}) == "extract_pdf"
    assert route_after_monitor({"file_type": "docx"}) == "extract_docx"
    assert route_after_monitor({"file_type": "image"}) == "extract_image"
    assert route_after_monitor({"file_type": "pdf", "skip_reason": "duplicate"}) == "skip"
    assert route_after_monitor({"error": "boom"}) == "fail"


def test_graph_compiles_with_expected_nodes():
    nodes = set(build_graph().get_graph().nodes)
    assert {"monitor", "extract_pdf", "extract_docx", "extract_image", "translate", "parse_fields", "fetch_erp",
            "data_validation", "business_validation", "report", "index", "fail",
            "load_for_revalidation"} <= nodes


def test_rag_graph_compiles_with_expected_nodes():
    nodes = set(build_rag_graph().get_graph().nodes)
    assert {"router", "sql_answer", "retrieve", "augment", "generate", "reflect", "rewrite"} <= nodes
