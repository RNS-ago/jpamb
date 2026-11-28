from pathlib import Path

import jpamb
from witness import collect


def candidates(signature):
    root = Path(__file__).resolve().parents[3]
    bc = jpamb.Bytecode(jpamb.Suite.from_workdir(root), jpamb.Effect(None))
    return collect(bc, jpamb.parse_methodid("jpamb.cases.Jdbc." + signature))


def test_candidates_respect_the_warning_partition():
    findings = candidates("queryAlternativesMismatch:(Z)V")
    finding, = findings
    assert finding.kind == "invalid-parameter-index"
    assert set(findings[finding]) == {(False,)}
    assert not candidates("queryAlternativesMatched:(ZI)V")


def test_intentional_reuse_has_no_data_corruption_oracle():
    findings = candidates("insertOrdersSharedCoupon:([II)V")
    assert any(f.kind == "retained-parameter" for f in findings)
    assert not any(findings.values())


def test_helper_updates_the_callers_statement():
    from combined import CombinedDomain, STRING_STUBS
    from jdbc_stubs import JDBC_STUBS
    from static import AbstractInterpreter

    root = Path(__file__).resolve().parents[3]
    bc = jpamb.Bytecode(jpamb.Suite.from_workdir(root), jpamb.Effect(None))
    method = jpamb.parse_methodid("jpamb.cases.Jdbc.bindCouponInHelper:(I)V")
    for value, expected in [(0, {"missing-parameter-binding"}), (5, set())]:
        ai = AbstractInterpreter.initial(bc, method, jpamb.Input.decode(f"({value})"),
                                         domain=CombinedDomain(), stubs=STRING_STUBS | JDBC_STUBS)
        while ai.worklist:
            ai.step()
        assert {finding.kind for finding in ai.findings} == expected
