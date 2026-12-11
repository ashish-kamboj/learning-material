# Apache Spark & PySpark Interview Questions

> A practical Spark interview guide covering architecture, APIs, performance tuning, SQL, streaming, and real-world PySpark examples.

## Table of Contents

- [Fundamentals](#fundamentals)
- [Architecture and Execution](#architecture-and-execution)
- [RDDs, DataFrames, and Datasets](#rdds-dataframes-and-datasets)
- [PySpark SQL and DataFrame Operations](#pyspark-sql-and-dataframe-operations)
- [Performance and Optimization](#performance-and-optimization)
- [Joins, Data Skew, and Partitioning](#joins-data-skew-and-partitioning)
- [Caching, Persistence, and Checkpoints](#caching-persistence-and-checkpoints)
- [Spark Streaming](#spark-streaming)
- [Deployment and Cluster Management](#deployment-and-cluster-management)
- [Scenario-Based Questions](#scenario-based-questions)

---

## Fundamentals

### 1. What is Apache Spark?

Apache Spark is an open-source, distributed data-processing engine. It provides in-memory computation, fault-tolerance, and a unified API for batch processing, SQL, machine learning, graph processing, and streaming.

Key characteristics:

- **Fast:** Uses in-memory processing and the Tungsten execution engine.
- **Distributed:** Splits work across executors in a cluster.
- **Lazy:** Transformations build an execution plan; actions trigger execution.
- **Unified:** Spark SQL, MLlib, Structured Streaming, and graph APIs share the same engine.
- **Fault-tolerant:** Results can be recomputed from lineage and resilient storage.

### 2. What is the difference between a transformation and an action?

| Type | Execution | Examples |
|---|---|---|
| **Transformation** | Lazy; defines a logical operation | `select`, `filter`, `groupBy`, `join`, `map` |
| **Action** | Triggers execution | `count`, `collect`, `show`, `write`, `take`, `foreach` |

```python
filtered = df.filter(df.status == "ACTIVE")  # Transformation
count = filtered.count()                     # Action
```

Calling `count()` or another action starts the Spark job. Results of intermediate transformations are not necessarily materialized unless cached.

### 3. What is lazy evaluation in Spark?

Lazy evaluation means Spark does not execute most operations immediately. Instead, it creates an execution plan and optimizes it when an action is called. This enables:

- Combining operations
- Pushing filters close to the data source
- Eliminating unnecessary columns
- Selecting better join strategies
- Reusing partitions where possible

### 4. What is a DAG in Spark?

A **Directed Acyclic Graph (DAG)** describes the sequence of operations and dependencies in a job. It has no cycles.

Spark converts:

1. DataFrame operations into an unresolved logical plan.
2. The resolved logical plan into an optimized logical plan.
3. The optimized plan into one or more physical plans.
4. The physical plan into stages and tasks.

The DAG Scheduler breaks the DAG into stages based on shuffle boundaries. The Task Scheduler submits tasks to executors.

---

## Architecture and Execution

### 5. Explain the Spark execution architecture.

```text
Driver
├── SparkSession
├── DAG Scheduler
├── Task Scheduler
├── Execution plan and query optimizer
└── Cluster Manager client

Cluster Manager
└── Allocates executors

Executors
├── Execute tasks
├── Cache data
└── Report task state and metrics to the driver
```

- **Driver:** Runs `SparkSession`, builds plans, schedules work, and coordinates jobs.
- **Cluster manager:** Allocates cluster resources. Examples include YARN, Kubernetes, and Spark Standalone.
- **Executor:** Runs tasks in JVM processes and stores cached or shuffle data.
- **Task:** The smallest unit of work sent to one partition.
- **Job:** Created by an action.
- **Stage:** A set of tasks separated by shuffle boundaries.

### 6. What are a worker, executor, and core in Spark Standalone?

- **Worker (or Worker node):** A node in the Standalone cluster that registers with the master and launches executor processes.
- **Executor:** A JVM process launched for an application. It executes tasks and stores cached data.
- **Core:** An execution thread available to an executor. A core executes one task at a time.

The following are separate limits:

- `spark.executor.cores` controls cores per executor.
- `spark.executor.instances` controls the number of executors.
- `spark.task.cpus` controls cores required by one task.

### 7. What happens when an action is called?

1. Spark creates a job.
2. The Catalyst optimizer optimizes the logical and physical plans.
3. The DAG Scheduler divides the plan into stages.
4. Shuffles create stage boundaries.
5. The Task Scheduler submits tasks.
6. Executors process partitions.
7. Results are returned or written.

### 8. What is the difference between narrow and wide transformations?

| Narrow transformation | Wide transformation |
|---|---|
| One output partition depends on at most one input partition | One output partition depends on multiple input partitions |
| Usually no shuffle | Requires a shuffle |
| Examples: `filter`, `select`, `map`, `flatMap` | Examples: `groupBy`, `join`, `distinct`, `repartition`, `orderBy` |

Narrow operations can be pipelined. Wide operations create stage boundaries because partition data must be exchanged across the cluster.

### 9. What is the Spark Catalyst optimizer?

Catalyst is Spark SQL's query optimizer. It:

1. Analyzes and resolves the logical plan.
2. Applies logical optimizations such as predicate pushdown and column pruning.
3. Generates physical plans.
4. Uses cost-based or adaptive rules to choose an execution strategy.
5. Generates JVM bytecode with code generation.

DataFrame and Spark SQL APIs benefit from Catalyst. RDD operations do not receive the same relational optimization.

---

## RDDs, DataFrames, and Datasets

### 10. What is an RDD?

An **Resilient Distributed Dataset (RDD)** is an immutable, partitioned collection of records with fault-tolerant lineage.

Important properties:

- Lazily evaluated
- Partitioned across nodes
- Can be cached or persisted
- Recomputable after failure using lineage
- Supports low-level transformations and actions

RDDs are useful for unstructured data or custom distributed algorithms. For structured data, DataFrames are usually simpler and faster.

### 11. What is the difference between RDD, DataFrame, and Dataset?

| Feature | RDD | DataFrame | Dataset |
|---|---|---|---|
| Abstraction | Row of objects | Named, typed columns | JVM object plus schema |
| Schema | No fixed schema | Schema known to Spark | Strongly typed JVM schema |
| Optimization | User-defined RDD operations | Catalyst and Tungsten | Catalyst and Tungsten |
| API availability | All Spark languages | All Spark languages | Scala and Java |
| Serialization | Java/Kryo or PySpark serialization | Optimized internal encoding | Optimized internal encoding |
| Best use | Unstructured/custom processing | Structured and semi-structured data | Scala/Java compile-time type safety |

PySpark uses DataFrames; it does not expose the JVM `Dataset` abstraction that Scala and Java provide.

### 12. What is the difference between `persist()` and `cache()`?

`cache()` is a convenience method for `persist()` using Spark's default caching storage level.

```python
df.persist()  # Default caching storage level
df.cache()
```

To explicitly control storage:

```python
from pyspark import StorageLevel

df.persist(StorageLevel.MEMORY_AND_DISK)
```

Cached data is computed only after an action and remains until `unpersist()` or application cleanup.

### 13. What is lineage?

Lineage is the sequence of transformations recorded for an RDD or DataFrame plan. If a partition is lost, Spark can recompute it from source data and prior transformations instead of relying only on replication.

Checkpointing differs from lineage: a checkpoint writes a reliable snapshot, while also truncating the logical lineage where supported.

---

## PySpark SQL and DataFrame Operations

### 14. How do you create a DataFrame in PySpark?

```python
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, IntegerType, StringType

spark = SparkSession.builder.appName("example").getOrCreate()

schema = StructType([
    StructField("id", IntegerType(), False),
    StructField("name", StringType(), True)
])

df = spark.createDataFrame([(1, "Alice"), (2, "Bob")], schema)
df.printSchema()
df.show()
```

Prefer an explicit schema for production reads instead of schema inference.

### 15. What is the difference between `select()` and `selectExpr()`?

```python
df.select("id", (df.amount * 1.18).alias("amount_with_tax"))

df.selectExpr("id", "amount * 1.18 AS amount_with_tax")
```

- `select()` uses DataFrame column expressions.
- `selectExpr()` accepts SQL expressions as strings.
- `selectExpr()` is convenient but may be less suitable for dynamic, type-safe application code.

### 16. What is the difference between `filter()` and `where()`?

They are aliases. Both accept the same DataFrame and SQL-style conditions.

```python
df.filter(df.age >= 18)
df.where("age >= 18")
```

### 17. How do `map()`, `flatMap()`, and `mapPartitions()` differ?

| Method | Output |
|---|---|
| `map` | One output element for each input element |
| `flatMap` | Zero or more output elements for each input element |
| `mapPartitions` | Processes all rows in a partition at once |

```python
words = df.select("text").rdd.flatMap(lambda row: row.text.split())
```

DataFrame APIs are preferred for structured work because Catalyst can optimize them. `mapPartitions` is useful when initialization can be reused for many rows, for example creating a database client or ML batch scorer.

### 18. What is `explode()`?

`explode()` converts an array or map column into multiple rows.

```python
from pyspark.sql.functions import explode

exploded = df.select("order_id", explode("items").alias("item"))
```

Use `posexplode()` to include an element's position, or `explode_outer()` to retain null or empty array values.

### 19. How do you handle null values?

```python
from pyspark.sql.functions import coalesce, col

clean = (
    df.withColumn("email", coalesce(col("email"), col("backup_email")))
      .fillna({"status": "UNKNOWN"})
      .dropna(subset=["customer_id"])
)
```

`NaN` and SQL `NULL` are different concepts. Spark's `isNull()`, `isNotNull()`, `dropna`, and `fillna` handle SQL nulls; `isnan()` handles floating-point NaN values.

### 20. How do you remove duplicate rows?

```python
df.distinct()
df.dropDuplicates(["customer_id", "order_id"])
```

`distinct()` uses all columns. `dropDuplicates()` uses the specified subset of columns.

### 21. How do you calculate row numbers or ranks within groups?

```python
from pyspark.sql import Window
from pyspark.sql.functions import row_number, rank, col

window = Window.partitionBy("department").orderBy(col("salary").desc())

ranked = df.withColumn("row_num", row_number().over(window)) \
           .withColumn("rank", rank().over(window))
```

Use `row_number()` for exactly one row per rank, `rank()` for gaps after ties, and `dense_rank()` for consecutive ranks.

### 22. How do you read and write Parquet?

```python
df = spark.read.schema(schema).parquet("/data/input")

df.write.mode("overwrite").partitionBy("country").parquet("/data/output")
```

The default `spark.sql.parquet.compression.codec` is usually `snappy`. The effective codec can be overridden by Spark configuration and writer options.

### 23. What is a broadcast join?

A broadcast join sends a small table to every executor, allowing Spark to avoid a shuffle of the large table.

```python
from pyspark.sql.functions import broadcast

result = orders.join(broadcast(customers), "customer_id", "inner")
```

Spark may choose broadcasting automatically with Adaptive Query Execution or `spark.sql.autoBroadcastJoinThreshold`. Do not broadcast a table without considering executor memory.

---

## Performance and Optimization

### 24. How do `repartition()` and `coalesce()` differ?

| Operation | Shuffle | Partition use |
|---|---:|---|
| `repartition(n)` | Yes | Increase or decrease partitions evenly |
| `coalesce(n)` | Usually no | Efficiently reduce partitions |

```python
df.repartition(200, "account_id")  # Hash partition by column
df.coalesce(20)                    # Reduce partition count locally
```

Choose partition count based on parallelism and data size. A useful starting point is to produce partitions of roughly 128 MB, while keeping task count appropriate for available cores.

### 25. What is Adaptive Query Execution (AQE)?

AQE adjusts a query's physical plan at runtime using shuffle and partition statistics. It can:

- Convert sort merge joins to broadcast joins
- Coalesce small shuffle partitions
- Detect skewed joins and split skewed partitions
- Handle inaccurate or unavailable cardinality estimates

AQE is enabled by default in recent Spark releases. It should complement, not replace, good partitioning and file layout.

### 26. What causes a shuffle and how can it be reduced?

Common shuffle operations include `groupBy`, `join`, `repartition`, `distinct`, and `orderBy`.

To reduce shuffle:

- Filter and project early.
- Broadcast genuinely small tables.
- Partition data by join keys before repeated joins.
- Use `coalesce` after filters instead of repartitioning.
- Avoid unnecessary wide operations.
- Use bucketing only when repeated joins justify the write-time cost.
- Enable AQE and choose appropriate shuffle partition settings.

### 27. What is the difference between `cache`, `checkpoint`, and shuffle files?

| Mechanism | Purpose | Fault-tolerance behavior |
|---|---|---|
| `cache/persist` | Reuse a DataFrame/RDD | Uses existing lineage; recomputes missing partitions |
| Local checkpoint | Truncate execution lineage with a local, less durable checkpoint | Not reliable across failures |
| Reliable checkpoint | Persist to durable checkpoint storage | Data and lineage behavior support recovery |
| Shuffle files | Store intermediate shuffle output | Managed for job execution; not an application cache |

Cache is optimization, not guaranteed persistence. Do not depend on it for correctness.

### 28. How do you tune Spark memory?

The main settings include:

- `spark.executor.memory`
- `spark.executor.memoryOverhead`
- `spark.executor.cores`
- `spark.sql.shuffle.partitions`
- `spark.sql.adaptive.enabled`
- `spark.sql.adaptive.coalescePartitions.enabled`
- `spark.sql.adaptive.skewJoin.enabled`

Before tuning, inspect Spark UI for:

- Idle or skewed tasks
- Large shuffle reads/writes
- Excessive garbage collection
- Repeated data scans
- Spilled shuffle or storage
- Blocked stages

### 29. What are data skew and data skew join?

Data skew occurs when a few partitions contain substantially more records than others. Symptoms include one or two tasks running much longer than all other tasks.

Mitigations include:

- Identify skewed keys.
- Salt skewed keys and apply a two-stage join.
- Enable AQE skew join optimization.
- Broadcast a smaller side when appropriate.
- Repartition or preaggregate intelligently.
- Filter irrelevant skewed data early.

### 30. How do you handle a skewed join in PySpark?

```python
from pyspark.sql.functions import col, explode, lit, sequence

# Simplified example: salted skewed key
salt_count = 8
left_salted = left.withColumn(
    "salt",
    (col("id") % salt_count).cast("int")
)
right_exploded = right.withColumn(
    "salt",
    explode(sequence(lit(0), lit(salt_count - 1)))
)

result = left_salted.join(
    right_exploded,
    ["id", "salt"],
    "left"
)
```

In production, only salt keys known to be skewed and handle non-skewed keys in a separate join. A broadcaster or AQE strategy may be simpler.

### 31. What is a broadcast variable?

A broadcast variable is a read-only variable distributed efficiently to executors:

```python
lookup = spark.sparkContext.broadcast({"US": "United States", "IN": "India"})

countries = lookup.value
```

Use it for small lookup data that is reused in tasks. Do not mutate or update the original distributed value. A broadcast join is a query optimization; a broadcast variable is an application-level distributed value.

### 32. What is an accumulator?

An accumulator is a write-only variable for the driver that tasks can add values to, commonly used for counters or diagnostics.

```python
invalid_rows = spark.sparkContext.accumulator(0)

def validate(row):
    if row.amount is None:
        invalid_rows.add(1)
    return row
```

Accumulators should not be the source of application correctness because task retries or speculative execution can update them more than once.

---

## Joins, Data Skew, and Partitioning

### 33. Which join types does PySpark support?

PySpark supports `inner`, `cross`, `outer`/`full`, `left`/`left_outer`, `right`/`right_outer`, `left_semi`, `left_anti`, and related SQL join forms.

```python
df1.join(df2, "id", "left")
df1.join(df2, df1.id == df2.customer_id, "left_anti")
```

- **Left semi:** returns left rows having a match, without right columns.
- **Left anti:** returns left rows having no match.

### 34. How do you avoid duplicate columns after a join?

Prefer joining on a common key:

```python
orders.join(customers, "customer_id", "left")
```

For different column names, select and alias only the required columns:

```python
result = orders.join(
    customers.select("customer_id", "name"),
    orders.customer_id == customers.customer_id,
    "left"
).drop(customers.customer_id)
```

### 35. What is bucketing?

Bucketing pre-partitions tables by a bucket key when writing. It can avoid a shuffle for future compatible joins:

```python
(
    df.write
      .bucketBy(32, "customer_id")
      .sortBy("customer_id")
      .mode("overwrite")
      .saveAsTable("bucketed_orders")
)
```

Bucketed tables are useful only for repeated joins on compatible keys. Bucketing every table adds storage and maintenance cost.

---

## Caching, Persistence, and Checkpoints

### 36. How do you cache a DataFrame and remove it?

```python
df.cache()
df.count()         # Materialize the cache
df.show()
df.unpersist()
```

Call `unpersist()` explicitly when the DataFrame is no longer needed, especially in long-running jobs or notebooks.

### 37. How does Spark fault tolerance work?

For RDDs and distributed DataFrame plans, Spark tracks lineage. If a partition is lost, it recomputes only the lost partition from source data and previous transformations.

Caching is not a durability mechanism. External sinks and machine state can require additional application-level handling.

### 38. When should you checkpoint?

Checkpointing is useful for:

- Iterative algorithms
- Very deep or complex lineages
- Graph operations
- Structured Streaming state
- Limiting long lineage chains

```python
spark.sparkContext.setCheckpointDir("/checkpoints")
checkpointed = df.checkpoint(eager=True)
```

For a production reliable checkpoint, use durable storage accessible to all executors. Reliable checkpointing is more expensive than caching.

---

## Spark Streaming

### 39. What is Structured Streaming?

Structured Streaming is Spark SQL's streaming API. It treats live data as a continuously appended table and supports event-time processing, stateful operations, checkpoints, and exactly-once output in compatible sinks and configurations.

```python
stream = (
    spark.readStream.format("kafka")
         .option("kafka.bootstrap.servers", "broker:9092")
         .option("subscribe", "events")
         .load()
)
```

### 40. What is the difference between micro-batch and continuous processing?

- **Micro-batch:** The default mode. Spark processes newly available data in batches.
- **Continuous processing:** Attempts low-latency record processing, but supports a narrower set of operations and sinks than micro-batch.

Most production pipelines use micro-batch or a compatible managed streaming service because it provides broader operational support.

### 41. What is a watermark?

A watermark tells Spark how much event-time delay to tolerate before discarding late state.

```python
from pyspark.sql.functions import window

events = events.withWatermark("event_time", "10 minutes")

counts = events.groupBy(
    window("event_time", "5 minutes")
).count()
```

A longer watermark retains state longer and accepts more late records. A shorter watermark reduces memory and state usage.

### 42. What do `outputMode` values mean?

- **Append:** Add final records to the sink.
- **Complete:** Rewrite all aggregate result rows.
- **Update:** Write only rows updated since the previous trigger.

Supported output modes depend on the query and sink.

### 43. What is exactly-once processing?

Exactly-once means each logical result is committed once despite retries or failures. It requires compatible sources, state checkpoints, and sinks or transactional writes.

Spark can provide end-to-end exactly-once semantics with the right source offsets and transactional sink implementation, but it cannot guarantee exactly once across arbitrary external systems.

---

## Deployment and Cluster Management

### 44. What cluster managers does Spark support?

Spark commonly runs with:

- Standalone
- Apache YARN
- Kubernetes
- Managed cluster services
- Apache Mesos, historically and with reduced current relevance

Cluster managers are responsible for container and executor resource allocation. Spark's application code and DataFrame APIs remain largely independent of the manager.

### 45. What is the difference between client and cluster deploy mode?

| Deploy mode | Driver location | Common use |
|---|---|---|
| `client` | Outside the cluster, on the submitting machine | Development and notebooks |
| `cluster` | Inside the cluster | Production batch jobs |

In cluster mode, the driver does not depend on an interactive machine remaining reachable.

### 46. How do you run a PySpark application?

```bash
spark-submit \
  --master yarn \
  --deploy-mode cluster \
  --conf spark.executor.instances=10 \
  --conf spark.executor.cores=4 \
  --conf spark.executor.memory=8g \
  jobs/daily_report.py
```

Pass secrets through a secrets manager or protected cluster mechanism. Avoid hardcoding credentials in source code or command-line arguments.

### 47. What is dynamic allocation?

Dynamic allocation adds and removes executors based on pending work.

In cluster managers where it is supported, it can reduce idle resources. It depends on a suitable shuffle service or Kubernetes executor cleanup configuration and may be less predictable for latency-sensitive workloads.

---

## Scenario-Based Questions

### 48. How would you optimize a Spark job that takes too long?

1. Inspect the Spark UI and identify the slowest stages and tasks.
2. Check for data skew and partition skew.
3. Verify that necessary shuffle and input partitions exist.
4. Enable predicate pushdown and column pruning.
5. Use broadcast joins for genuinely small tables.
6. Check join, filter, and aggregation order.
7. Enable and validate Adaptive Query Execution.
8. Cache only reused intermediates.
9. Check executor memory, garbage collection, spill, and shuffle metrics.
10. Re-test with one change at a time.

### 49. How would you process a 500 GB CSV file efficiently?

- Read with an explicit schema.
- Filter early and select only required columns.
- Use columnar Parquet or ORC for repeatable workloads.
- Tune input and shuffle partition sizes.
- Avoid `inferSchema` on huge CSV reads.
- Repartition only before operations that require a partition layout change.
- Use Z-order or partition pruning where supported and appropriate.
- Write partitioned Parquet only if a stable, low-cardinality partition key exists.

Do not partition by a high-cardinality column such as a timestamp or identifier.

### 50. How do you handle bad records during file ingestion?

```python
schema = "id INT, event_time TIMESTAMP, payload STRING"

df = (
    spark.read
         .option("mode", "PERMISSIVE")
         .option("columnNameOfCorruptRecord", "_corrupt_record")
         .schema(schema)
         .json("/data/events")
)

good = df.filter(df._corrupt_record.isNull()).drop("_corrupt_record")
bad = df.filter(df._corrupt_record.isNotNull())
```

Validate required columns and record counts, and route bad records to a quarantine location for auditing.

### 51. How would you write a DataFrame once per key, without losing data?

Use partitioning and file formats appropriate to downstream access:

```python
df.write.mode("overwrite").partitionBy("country").parquet("/data/events")
```

For transactional lakehouse writes, use the table format's transaction API, such as Delta Lake merge operations. Avoid relying on directory overwrite when concurrent writers or partial failures are possible.

### 52. How do you process only new files in a batch pipeline?

Options include:

- Store the last successful source checkpoint or watermark.
- Use file-modification metadata and a durable control table.
- Compare input file names or paths with a processed-files table.
- Reuse an incremental source or managed ingestion service.
- In Structured Streaming, use checkpointed file or Kafka offsets.

The best option depends on exactly-once requirements and source retention.

### 53. How do you implement a schema evolution-safe reader?

```python
df = (
    spark.read
         .format("delta")
         .option("mergeSchema", "true")
         .load("/data/events")
)
```

Only merge compatible schema changes, validate dropped or renamed fields, and version breaking changes. In open file formats, maintain an explicit contract or use a curated schema registry.

### 54. How would you calculate daily active users?

```python
from pyspark.sql.functions import col, countDistinct, to_date

dau = (
    events
    .filter(col("event_time").isNotNull())
    .withColumn("event_date", to_date("event_time"))
    .groupBy("event_date")
    .agg(countDistinct("user_id").alias("daily_active_users"))
)
```

Clarify timezone, de-duplication window, bot filtering, and late-event behavior before implementing.

### 55. Why can `count()` be expensive?

`count()` triggers a Spark action and may scan source partitions. It can also trigger expensive transformations or full shuffle and aggregation stages that occur before the count.

Use metadata, catalog statistics, or partition-level estimates when exact counts are unnecessary. Use `countDistinct()` carefully because it requires deduplication and shuffle.

### 56. What is PySpark UDF and when should you use it?

A Python UDF executes Python code for each row and can introduce serialization and process overhead.

```python
from pyspark.sql.functions import udf
from pyspark.sql.types import StringType

@udf(returnType=StringType())
def normalize(value):
    return value.strip().lower() if value else None
```

Prefer built-in Spark SQL functions. Built-ins run in the JVM or vectorized engine and can be optimized by Catalyst. Use a UDF only when no suitable built-in or SQL expression exists.

### 57. What is `foreachBatch` in Structured Streaming?

`foreachBatch` applies a batch function to each micro-batch output. It is useful for merge operations and sinks that require batch APIs.

```python
query = (
    stream.writeStream
          .foreachBatch(write_delta_batch)
          .option("checkpointLocation", "/checkpoints/events")
          .start()
)
```

The function must be deterministic and account for duplicate reruns. The checkpoint provides offset state, but sink transactions must be designed for replay safety.

### 58. How would you diagnose a job that is slow only in production?

Compare:

- Input size and file layout
- Partition and executor counts
- Data skew
- Production cluster configuration
- Spark UI stages and SQL plans
- Source and sink throughput
- Network, storage, and credentials
- Broadcast thresholds and AQE settings
- Historical configuration and code differences

Reproduce with a representative data sample. Comparing plans and metrics is more reliable than changing multiple settings together.

---

## Quick Revision Checklist

- Driver vs. executor vs. task vs. stage
- Transformation vs. action
- Narrow vs. wide transformations
- RDD vs. DataFrame vs. Dataset
- Catalyst and AQE
- Shuffle and partition tuning
- Broadcast join, broadcast variable, and accumulator
- Cache vs. persist vs. checkpoint
- Inner and outer joins
- Data skew and salting
- Structured Streaming watermark and checkpoint
- Client and cluster deploy modes
- Built-in functions vs. Python UDFs

## Useful Official References

- [Apache Spark Documentation](https://spark.apache.org/docs/latest/)
- [RDD Programming Guide](https://spark.apache.org/docs/latest/rdd-programming-guide.html)
- [Spark SQL, DataFrames and Datasets](https://spark.apache.org/docs/latest/sql-programming-guide.html)
- [Structured Streaming Programming Guide](https://spark.apache.org/docs/latest/structured-streaming-programming-guide.html)
- [Monitoring and Instrumentation](https://spark.apache.org/docs/latest/monitoring.html)
