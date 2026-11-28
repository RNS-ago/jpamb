"""Generate JUnit witnesses by replaying bounded inputs against the JDBC benchmark."""
import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import islice, product
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import jpamb
import jvm
from abstractions import Interval
from combined import STRING, STRING_STUBS, CombinedDomain
from jdbc_scan import scan
from jdbc_stubs import JDBC_STUBS
from static import PARTITION_BUDGET, Finding, partition_results, partitions


# Vendor error codes for the H2 benchmark driver. 90008 also covers other
# invalid arguments, so the parameterIndex check below is essential.
CODES = {
    "invalid-parameter-index": (90008,),
    "missing-parameter-binding": (90012,),
    "closed-statement": (90007,),
    "unknown-column": (42122, 42102, 42104),
    "text-in-int-column": (22018,),
}


def values(typ, region, constants):
    if isinstance(typ, jvm.Boolean):
        return [b for b in (False, True) if region.may_equal(int(b))]
    if isinstance(typ, jvm.Int):
        # Prefer short loop runs; include the closest point in a distant region.
        near = min(region.max, max(region.min, 0))
        candidates = dict.fromkeys([0, 1, 2, -1, near, *sorted(constants, key=lambda x: (abs(x), x))])
        return [n for n in candidates if region.may_equal(n)]
    if typ == STRING:
        return ["0", "text"]
    if isinstance(typ, jvm.Array) and isinstance(typ.contains, jvm.Int):
        return [(), (0,), (1,), (1, 0), (0, 1), (1, 2)]
    return []


def literal(typ, value):
    if isinstance(typ, jvm.Boolean) and type(value) is bool:
        return str(value).lower()
    if isinstance(typ, jvm.Int) and type(value) is int and -(2**31) <= value < 2**31:
        return str(value)
    if typ == STRING and type(value) is str:
        return json.dumps(value)
    if isinstance(typ, jvm.Array) and isinstance(typ.contains, jvm.Int) and isinstance(value, tuple):
        return "new int[]{" + ", ".join(literal(typ.contains, n) for n in value) + "}"
    raise ValueError(f"Invalid replay input {value!r} for {typ}")


def test_body(finding, inputs, lines=(), entry=None):
    method = entry or finding.pc.method
    if len(inputs) != len(method.extension.params):
        raise ValueError("Replay requires a concrete witness input for each parameter")
    args = ", ".join(literal(t, v) for t, v in zip(method.extension.params, inputs))
    owner, name = method.classname.dotted(), method.extension.name
    call = f"{owner}.{name}({args})"
    if finding.kind == "retained-parameter" and lines:
        body = [f"AssertionError error = assertThrows(AssertionError.class, () -> {call});"]
    elif finding.kind in CODES:
        body = [f"SQLException error = assertThrows(SQLException.class, () -> {call});"]
        codes = CODES[finding.kind]
        if len(codes) == 1:
            body.append(f"assertEquals({codes[0]}, error.getErrorCode());")
        else:
            body.append("assertTrue(" + " || ".join(f"error.getErrorCode() == {c}" for c in codes) + ");")
        if finding.kind == "invalid-parameter-index":
            body.append('assertTrue(error.getMessage().contains("parameterIndex"), error::getMessage);')
    else:
        raise ValueError(f"Unsupported replay oracle: {finding.kind}")
    if lines:
        site = finding.pc.method
        owner, name = site.classname.dotted(), site.extension.name
        match = " || ".join(f"f.getLineNumber() == {n}" for n in sorted(set(lines)))
        body += ["assertTrue(java.util.Arrays.stream(error.getStackTrace()).anyMatch(f ->",
                 f'    f.getClassName().equals("{owner}") && f.getMethodName().equals("{name}")',
                 f"    && ({match})), error::toString);"]
    return "\n".join("        " + line for line in body)


def suite_source(tests):
    methods = "\n\n".join(f"    @Test\n    void {name}() {{\n{body}\n    }}" for name, body in tests)
    return ("import java.sql.SQLException;\nimport org.junit.jupiter.api.Test;\n"
            "import static org.junit.jupiter.api.Assertions.*;\n\n"
            f"public class JdbcWitnessTest {{\n{methods}\n}}\n")


def render_junit(finding: Finding, inputs=()):
    return suite_source([("reproduceWarning", test_body(finding, inputs))])


def oracle_lines(finding, code):
    """Match the reported source line, or the benchmark's deferred observation."""
    ops = code["bytecode"]
    def line(pc):
        return next(row["line"] for row in reversed(code["lines"]) if row["offset"] <= pc)

    pc = finding.pc.offset
    if finding.kind == "retained-parameter":
        # Retention is legal. These benchmark-specific postconditions detect
        # a stale coupon by reading the actual stored row(s) after execution.
        contracts = {
            ("jpamb.cases.Jdbc.insertOrders:([I)V", "addBatch"): "couponsMatch",
            ("jpamb.cases.Jdbc.reuseAfterBatch:(I)V", "executeUpdate"): "couponOf",
        }
        key = finding.pc.method.encode(), ops[pc].get("method", {}).get("name")
        check = contracts.get(key)
        return [line(i) for i, op in enumerate(ops) if check
                and op.get("method", {}).get("name") == check
                and op["method"]["ref"].get("name") == "jpamb/utils/Db"]
    if finding.kind not in CODES:
        return []
    lines = [line(pc)]
    if finding.kind == "text-in-int-column":
        # H2 may defer conversion until execute. Attribute that failure only
        # for a method with a single setter of text and a single execution.
        calls = [(i, op["method"]["name"]) for i, op in enumerate(ops) if op["opr"] == "invoke"
                 and op["method"]["ref"].get("name") == "java/sql/PreparedStatement"]
        executions = [i for i, n in calls if n in {"execute", "executeQuery", "executeUpdate"}]
        if sum(n == "setString" for _, n in calls) == len(executions) == 1 and executions[0] > pc:
            lines.append(line(executions[0]))
    return lines


def collect(bc, method):
    raw = bc.suite.findmethod(method, eff=bc.eff)["code"]
    hints = scan(bc.getmethod(method), PARTITION_BUDGET)
    candidates = defaultdict(dict)
    runs = partition_results(bc, method, CombinedDomain(hints.constants),
                             STRING_STUBS | JDBC_STUBS, partitions(hints.selected))
    for part, _, findings, incomplete in runs:
        if incomplete:
            print(f"{method}: analysis step limit", file=sys.stderr)
        for finding in sorted(findings, key=lambda f: (f.pc.offset, f.kind)):
            trials = candidates[finding]
            source = raw if finding.pc.method == method else bc.suite.findmethod(finding.pc.method, eff=bc.eff)["code"]
            lines = oracle_lines(finding, source)
            if lines:
                choices = [values(t, part.get(i, Interval.top()), hints.constants)
                           for i, t in enumerate(method.extension.params)]
                for args in islice(product(*choices), 32):
                    trials[args] = test_body(finding, args, lines, method)
    return candidates


def replay(tests, classes, h2, junit):
    """Execute candidate JUnit methods and read individual platform verdicts."""
    with TemporaryDirectory() as temp:
        work = Path(temp)
        source = work / "JdbcWitnessTest.java"
        source.write_text(suite_source(tests))
        cp = os.pathsep.join(map(str, (work, classes, h2, junit)))
        subprocess.run(["javac", "-cp", cp, str(source)], check=True, timeout=60)
        result = subprocess.run(["java", "-ea", "-Xmx512m", "-jar", str(junit), "execute",
                                 "--class-path", cp, "--select-class", "JdbcWitnessTest",
                                 "--reports-dir", temp, "--details", "none", "--disable-banner"],
                                capture_output=True, text=True, timeout=120)
        if result.returncode not in (0, 1):
            raise RuntimeError(result.stderr or result.stdout)
        report = ET.parse(work / "TEST-junit-jupiter.xml")
        seen, passed = set(), set()
        for case in report.findall(".//testcase"):
            name = case.attrib["name"].removesuffix("()")
            seen.add(name)
            if all(case.find(tag) is None for tag in ("failure", "error", "skipped")):
                passed.add(name)
        if seen != {name for name, _ in tests}:
            raise RuntimeError("JUnit did not report every candidate")
        return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("methods", nargs="+", help="JPAMB method identifiers")
    parser.add_argument("--h2", type=Path, default=Path(jpamb.H2_JAR))
    parser.add_argument("--junit", required=True, type=Path, help="JUnit Platform Console standalone jar")
    args = parser.parse_args()
    if not all(p.is_file() for p in (args.h2, args.junit)):
        parser.error("H2 and JUnit standalone jars are required")
    if sha256(args.h2.read_bytes()).hexdigest() != jpamb.H2_SHA256:
        parser.error("Expected the benchmark H2 2.5.252 jar")
    bc = jpamb.Bytecode(*jpamb.setup())
    tests, groups = [], {}
    for signature in dict.fromkeys(args.methods):
        method = jpamb.parse_methodid(signature)
        try:
            found = collect(bc, method)
        except NotImplementedError as e:
            print(f"{method}: analysis unsupported ({e})", file=sys.stderr)
            continue
        for finding, trials in found.items():
            names = []
            for body in trials.values():
                name = f"{method.extension.name}_{finding.kind.replace('-', '_')}_{finding.pc.offset}_{len(tests)}"
                tests.append((name, body))
                names.append(name)
            groups[method, finding] = names
    passed = replay(tests, bc.suite.classfiles_folder, args.h2, args.junit) if tests else set()
    bodies = dict(tests)
    witnesses = []
    for (method, finding), names in groups.items():
        first = next((name for name in names if name in passed), None)
        status = "confirmed" if first else ("unconfirmed" if names else "no replay oracle or inputs")
        location = str(finding.pc) if finding.pc.method == method else f"{method} via {finding.pc}"
        print(f"{location} {finding.kind}: {status}", file=sys.stderr)
        if first:
            witnesses.append((first, bodies[first]))
    print(suite_source(witnesses), end="")


if __name__ == "__main__":
    main()
