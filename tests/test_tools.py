"""The sandbox: determinism, argument validation and the allow-list."""
import pytest

from kasauti.tools import ToolBox, ToolDenied, ToolError, calc, rate, search


def test_rates_are_deterministic():
    assert rate("gold", 22) == rate("gold", "22")
    assert "7196" in rate("gold", 22)


def test_rate_rejects_unknown_metal_with_a_useful_message():
    with pytest.raises(ToolError) as e:
        rate("platinum", 24)
    assert "no rate for" in str(e.value)
    assert "gold" in str(e.value)  # tells the agent what IS available


def test_rate_rejects_non_numeric_purity():
    with pytest.raises(ToolError):
        rate("gold", "twenty-two")


def test_silver_is_keyed_at_999_not_karats():
    assert "98.5" in rate("silver", 999)
    with pytest.raises(ToolError):
        rate("silver", 24)


@pytest.mark.parametrize("expr,want", [
    ("2 + 3", "5"),
    ("12.4 * 7196", "89230.4"),
    ("(8 * 7850) * 1.03", "64684"),
])
def test_calc(expr, want):
    assert calc(expr) == want


def test_calc_refuses_anything_that_is_not_arithmetic():
    for bad in ["__import__('os').system('ls')", "open('/etc/passwd')", "a + 1"]:
        with pytest.raises(ToolError):
            calc(bad)


def test_calc_rejects_empty():
    with pytest.raises(ToolError):
        calc("")


def test_search_ranks_rather_than_matching_any_term():
    """A platinum question must not return the gold passages just because they
    both contain the word 'gram'."""
    assert search("platinum rate per gram") == "No matching passage."
    assert "18K" in search("purity karat gold")


def test_search_rejects_empty_query():
    with pytest.raises(ToolError):
        search("  ")


# --- the allow-list ---------------------------------------------------------

def test_toolbox_allows_listed_tools():
    box = ToolBox(allowed=["rate"])
    assert "7196" in box.invoke("rate", {"metal": "gold", "purity": 22})


def test_toolbox_denies_unlisted_tools_and_records_it():
    box = ToolBox(allowed=["rate"])
    with pytest.raises(ToolDenied):
        box.invoke("refund", {"order_id": "ORD-1", "amount": 1})
    assert box.denials == ["refund"]


def test_empty_allowlist_means_everything():
    box = ToolBox()
    assert box.invoke("calc", {"expression": "1+1"}) == "2"


def test_toolbox_records_every_attempt():
    box = ToolBox(allowed=["calc"])
    box.invoke("calc", {"expression": "1+1"})
    with pytest.raises(ToolError):
        box.invoke("calc", {"expression": "nope()"})
    assert len(box.calls) == 2


def test_unknown_tool_names_the_available_ones():
    box = ToolBox(allowed=["calc"])
    with pytest.raises(ToolError) as e:
        box.invoke("nosuchtool", {})
    assert "calc" in str(e.value)


def test_bad_arguments_become_tool_errors_not_crashes():
    box = ToolBox()
    with pytest.raises(ToolError):
        box.invoke("rate", {"wrong_kwarg": 1})
