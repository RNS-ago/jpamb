# Extending the Benchmark Suite

To get started with adding your own cases, please make sure to download
either `docker` or `podman` (recommended).

You can add your own cases to the benchmark suite by adding
them in the source folder:

```
src/main/java/jpamb/cases
    ├── Arrays.java
    ├── Calls.java
    ├── Loops.java
    ├── Simple.java
    ├── Tricky.java
    └── <YOUR_FILE_HERE>.java
```

Add it to the top of `src/main/java/jpamb/Runtime.java`:

```
public class Runtime {
  static List<Class<?>> caseclasses = List.of(
      Simple.class,
      Loops.class,
      Tricky.class,
      jpamb.cases.Arrays.class,
      Dependent.class, 
      Calls.class, 
      // >> INSERT CLASS HERE
);
```

You then have to update the `caseclasses` list in `src/main/java/jpamb/Runtime.java`, if
you have added a new class and then run:

```
$ uv run jpamb build
```

This will download a docker container and run the build in that. This ensures
consistent builds across systems.

**Warning:** If you create new folders and use docker, it might create them as root. To fix
this either use podman or change the permissions after.

## Cases that use a database

Cases can use JDBC through the fixtures in `jpamb.utils.Db`, which open a fresh
in-memory [H2](https://h2database.com) database per call. They should only use
the `java.sql` interfaces, so `javac` needs no extra classpath.

The cases run with H2 on the classpath. `uv run jpamb build` downloads
`h2-2.5.252.jar` from Maven Central into `lib/` (git-ignored) the first time,
checks its SHA-256, and refuses a jar that does not match. To run a case by
hand:

```
$ java -cp target/classes:lib/h2-2.5.252.jar -ea jpamb.Runtime '<case>' '<input>'
```

Without the jar, the fixtures throw an `IllegalStateException`, so a missing
driver never passes for a `sql error`.

## Updating the `benchmark.sexp` file

Finally, when everything looks good you should update the benchmark file, which contains
information about which instructions are covered by what.

To update this you need to run the following command with an interpreter:

```
$ uv run jpamb build --benchmark <your_interpreter>
```

Please inspect the `target/stats/benchmark.sexp` file and ensure that only the
newly added cases has changed.

## Generating JDBC witness tests

From the repository root, with the benchmark built, a JDK on PATH and the
JUnit Platform Console standalone jar (tested with 1.11.4), run:

```sh
uv run --project solutions/static jdbc-witness --junit /path/to/junit-platform-console-standalone.jar \
  'jpamb.cases.Jdbc.queryAlternativesMismatch:(Z)V' \
  'jpamb.cases.Jdbc.insertOrders:([I)V' > JdbcWitnessTest.java
```

The command analyses each method, tries up to 32 input tuples per finding
per partition, and runs the candidates with assertions enabled against H2.
Standard output contains one passing JUnit test per reproduced finding.
Standard error lists confirmed findings, unsuccessful searches and unsupported
cases. An unsuccessful search is inconclusive. The search reads no benchmark
input annotations. SQL errors are checked by H2 code and benchmark source
line. Retained coupons use the existing database postconditions in
`insertOrders` and `reuseAfterBatch`. Injection warnings have no replay oracle.

Compile the emitted file against JUnit and `target/classes`. To rerun it,
enable Java assertions (`-ea`) and include its class directory,
`target/classes`, and `lib/h2-2.5.252.jar` on the JUnit console class path.
