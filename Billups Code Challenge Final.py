#%%
# Importing required libraries and defining Spark Session
import click
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

# Initialize Spark Session
def init_spark(app_name="BillupsCodeChallenge"):
    return (SparkSession.builder
    .appName(app_name)
    .getOrCreate())

#%%
# Data loading and cleaning
def load_and_clean(spark, merchants_path, transactions_path, merchants_col_to_read = None, transactions_col_to_read = None):
    if merchants_col_to_read is not None:
        merchants = spark.read.csv(merchants_path, header=True, inferSchema=True).select(merchants_col_to_read)
    else:
        merchants = spark.read.csv(merchants_path, header=True, inferSchema=True)
    merchants = merchants.toDF(*[c + "_m" for c in merchants.columns])
    if transactions_col_to_read is not None:
        transactions = spark.read.parquet(transactions_path).select(transactions_col_to_read)
    else:
        transactions = spark.read.parquet(transactions_path)
    transactions = transactions.toDF(*[c + "_t" for c in transactions.columns])
    df = (
        transactions
        .join(merchants, merchants.merchant_id_m == transactions.merchant_id_t, how="left")
        .withColumn(
            "merchant_name_m",
            F.coalesce(F.col("merchant_name_m"), F.col("merchant_id_t"))
        )
        .withColumn(
            "category_t",
            F.when(F.col("category_t").isNull(), F.lit("Unknown category"))
            .otherwise(F.col("category_t"))
        )
    )
    return df
#%%
# Starting Spark Session and Importing Data
spark = init_spark()
merchants_path = r"C:\Users\Bajo\Desktop\Billups Code Challenge\data\merchants.csv"
transactions_path = r"C:\Users\Bajo\Desktop\Billups Code Challenge\data\historical_transactions.parquet"
merchants_col_to_read = ["merchant_id"]
transactions_col_to_read = ["merchant_id", "transaction_id"]
df = load_and_clean(spark, merchants_path, transactions_path)

df.show()

#%%
# Defining Task 1 = Generate the top 5 merchants by purchase_amount for each month in the dataset, for each city in the dataset.
def task1(df, ts_col="purchase_date_t"):
    df = df.withColumn("month", F.date_format(F.col(ts_col), "MMM yyyy"))
    grouped = (df.groupBy("month", "city_id_t", "merchant_name_m")
        .agg(F.round(F.sum("purchase_amount_t"),2).alias("purchase_total"),
             F.count("*").alias("no_of_sales")))
    w = Window.partitionBy("month", "city_id_t").orderBy(F.col("purchase_total").desc())
    result = (grouped.withColumn("rank", F.row_number().over(w))
        .filter("rank <= 5"))
    return result

#%%
# Validating the Results for Task 1
# top_5_merchants_by_month_city = task1(df)
# top_5_merchants_by_month_city.show()

#%%
# Defining Task 2 = What is the average sale amount (purchase_amount) of each merchant in each state?
def task2(df):
    result = (df.groupBy("merchant_name_m", "state_id_t")
        .agg(F.round(F.avg("purchase_amount_t"),2).alias("avg_amount"))
        .orderBy(F.col("avg_amount").desc()))
    return result

#%%
# Validating Task 2 results
# avg_sale_amount_by_merchant_city = task2(df)
# avg_sale_amount_by_merchant_city.show()

#%%
# Defining Task 3: Identify the top 3 hours where the largest sales (purchase_amount) are recorded for each product category (category)
def task3(df, ts_col="purchase_date_t"):
    df = df.withColumn("hour", F.concat(F.format_string("%02d",F.hour(F.col(ts_col))), F.lit("00")))
    grouped = (df.groupBy("category_t", "hour")
        .agg(F.sum("purchase_amount_t").alias("total")))
    w = Window.partitionBy("category_t").orderBy(F.col("total").desc())
    result = (grouped.withColumn("rank", F.row_number().over(w))
        .filter("rank <= 3")).select("category_t", "hour")
    return result

#%%
# Validating Task 3 Results
# best_hour_per_category = task3(df)
# best_hour_per_category.show()

#%%
# Defining Task 4: In which cities are the most popular merchants located?
def task4(df, task_type = "merchant_popularity"):
    valid_options = {"merchant_popularity", "category_city"}
    if task_type not in valid_options:
        raise ValueError(f"Invalid task type. Expected one of {valid_options}, got {task_type}")
    elif task_type == "merchant_popularity":
        merchant_popularity = (df.groupBy("merchant_name_m", "city_id_m")
                          .agg(F.count("*").alias("no_of_sales"))
                          .orderBy(F.col("no_of_sales").desc()))
        return merchant_popularity
    elif task_type == "category_city":
        category_city = (df.groupBy("city_id_m", "category_t")
                     .agg(F.count("*").alias("no_of_sales"))
                     .orderBy(F.col("no_of_sales").desc()))
        return category_city

#%%
# Validating Task 4 Results
# popular_merchants = task4(df, "merchant_popularity")
# category_per_city = task4(df, "category_city")
# popular_merchants.show()
# category_per_city.show(category_per_city.count(), truncate = False)

#%%
# Defining CLI
@click.group()
def cli():
"""PySpark Merchant Analysis CLI"""
pass

@cli.command()
@click.option("--mode", type=click.Choice(["local", "cluster"]), default="local")
@click.option("--merchants", required=True)
@click.option("--transactions", required=True)
@click.option("--ts-col", default="purchase_datetime")
@click.argument("task", type=click.Choice(["task1","task2","task3","task4","task5","all"]))
@click.option("--subtask", type=click.Choice(["merchant_popularity", "category_city"]), default=None)
def run(merchants, transactions, ts_col, task, subtask):
    spark = init_spark()
    df = load_and_clean(spark, merchants, transactions)
    if task == "task1" or task == "all":
        task1(df, ts_col)
    if task == "task2" or task == "all":
        task2(df)
    if task == "task3" or task == "all":
        task3(df, ts_col)
    if task == "task4" or task == "all":
        task4(df, subtask or "merchant_popularity")
spark.stop()

if __name__ == "__main__":
    cli()