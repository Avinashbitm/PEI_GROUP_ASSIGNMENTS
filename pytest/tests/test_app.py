
import pytest
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

from common import build_enriched_orders, build_profit_aggregate_table, transform_customers, transform_products

# Same test data and assertions as the "Pyspark Unit Test" section of PEI_GROUP_Assignment.ipynb

#Test Case 1: Customer cleaning (name noise removed, address flattened)
def test_transform_customers_cleans_noise_and_keeps_address(spark_session):

    schema = StructType([
        StructField("customer_id", StringType(), True),
        StructField("customer_name", StringType(), True),
        StructField("email", StringType(), True),
        StructField("phone", StringType(), True),
        StructField("address", StringType(), True),
        StructField("segment", StringType(), True),
        StructField("country", StringType(), True),
        StructField("city", StringType(), True),
        StructField("state", StringType(), True),
        StructField("postal_code", StringType(), True),
        StructField("region", StringType(), True),
    ])

    raw_rows = [
        (
            "GH-14410",
            "Gary567 Hansen",
            "austindyer948@gmail.com",
            "001-542-415-0246x314",
            "00347 Murphy Unions\nAshleyton, IA 29814",
            "Home Office",
            "United States",
            "Chicago",
            "Illinois",
            "60653",
            "Central",
        ),
        (
            "CB-12025",
            "Cassandra Brandow",
            "breannamarsh754@gmail.com",
            "(248)934-4344",
            "USCGC Johnson\nFPO AE 24361",
            "Consumer",
            "United States",
            "East Orange",
            "New Jersey",
            "7017",
            "East",
        ),
        (
            "BD-11500",
            "Bradley Drucker",
            "brad@example.com",
            "357-484-2941x0453",
            "648 Garcia Light Apt. 666\nPrestonberg, AK 20231",
            "Corporate",
            "United States",
            "Richmond",
            "Virginia",
            "23223",
            "South",
        ),
        (
            "AR-10405",
            "Allen Rosenblatt",
            "allen@example.com",
            "490.046.4088x3297",
            "16623 Jordan Estate Suite 664\nEast Stephanie, CT 22452",
            "Consumer",
            "United States",
            "Los Angeles",
            "California",
            "90036",
            "West",
        ),
    ]

    #Create a DataFrame from the sample data
    df = spark_session.createDataFrame(raw_rows, schema=schema)

    #apply the transformation function from common.py
    cleaned = transform_customers(df)
    result = {row["customer_id"]: row.asDict() for row in cleaned.collect()}

    assert result["GH-14410"]["customer_name"] == "Gary Hansen"
    assert result["GH-14410"]["address"] == "00347 Murphy Unions, Ashleyton, IA 29814"
    assert result["GH-14410"]["city"] == "Chicago"
    assert result["GH-14410"]["state"] == "Illinois"

    assert result["CB-12025"]["customer_name"] == "Cassandra Brandow"
    assert result["BD-11500"]["customer_name"] == "Bradley Drucker"
    assert result["AR-10405"]["customer_name"] == "Allen Rosenblatt"


#Test Case 2: Product de-duplication (1 row per product_id)
def test_transform_products_deduplicates_by_product_id(spark_session):

    schema = StructType([
        StructField("product_id", StringType(), True),
        StructField("category", StringType(), True),
        StructField("sub_category", StringType(), True),
        StructField("product_name", StringType(), True),
        StructField("state", StringType(), True),
        StructField("price_per_product", DoubleType(), True),
    ])

    raw_rows = [
        (
            "FUR-CH-10002961",
            "Furniture",
            "Chairs",
            "Leather Task Chair, Black",
            "New York",
            81.882,
        ),
        (
            "FUR-FU-10004270",
            "Furniture",
            "Furnishings",
            "Eldon Image Series Desk Accessories, Burgundy",
            "Texas",
            1.672,
        ),
        (
            "FUR-FU-10004270",
            "Furniture",
            "Furnishings",
            "Executive Impressions 13\" Clairmont Wall Clock",
            "Oklahoma",
            19.23,
        ),
        (
            "OFF-BI-10004632",
            "Office Supplies",
            "Binders",
            "Ibico Hi-Tech Manual Binding System",
            "California",
            243.992,
        ),
    ]

    #Create a DataFrame from the sample data
    df = spark_session.createDataFrame(raw_rows, schema=schema)

    #apply the transformation function from common.py
    deduped = transform_products(df)
    ids = [row["product_id"] for row in deduped.collect()]

    assert len(ids) == len(set(ids))
    assert "FUR-FU-10004270" in ids


#Test Case 3: Profit aggregate populates customer_name and totals
def test_build_profit_aggregate_populates_customer_name(spark_session):

    orders_schema = StructType([
        StructField("row_id", IntegerType(), True),
        StructField("order_id", StringType(), True),
        StructField("order_date", StringType(), True),
        StructField("ship_date", StringType(), True),
        StructField("ship_mode", StringType(), True),
        StructField("customer_id", StringType(), True),
        StructField("product_id", StringType(), True),
        StructField("quantity", IntegerType(), True),
        StructField("price", DoubleType(), True),
        StructField("discount", DoubleType(), True),
        StructField("profit", DoubleType(), True),
    ])

    customers_schema = StructType([
        StructField("customer_id", StringType(), True),
        StructField("customer_name", StringType(), True),
        StructField("country", StringType(), True),
    ])

    products_schema = StructType([
        StructField("product_id", StringType(), True),
        StructField("category", StringType(), True),
        StructField("sub_category", StringType(), True),
    ])

    orders_rows = [
        (
            1,
            "CA-2016-117583",
            "27/11/2016",
            "30/11/2016",
            "Standard Class",
            "CB-12025",
            "OFF-BI-10004233",
            5,
            79.95,
            0.0,
            38.38,
        ),
        (
            2,
            "CA-2017-163006",
            "30/6/2017",
            "3/7/2017",
            "Standard Class",
            "GH-14410",
            "TEC-PH-10002584",
            2,
            1001.0,
            0.2,
            125.2,
        ),
        (
            3,
            "CA-2015-117828",
            "23/12/2015",
            "27/12/2015",
            "Standard Class",
            "BD-11500",
            "OFF-AP-10001563",
            4,
            194.32,
            0.0,
            56.35,
        ),
        (
            4,
            "CA-2014-157882",
            "3/10/2014",
            "5/10/2014",
            "Standard Class",
            "AR-10405",
            "FUR-CH-10002774",
            3,
            122.35,
            0.2,
            14.0,
        ),
    ]

    customer_rows = [
        ("CB-12025", "Cassandra Brandow", "United States"),
        ("GH-14410", "Gary Hansen", "United States"),
        ("BD-11500", "Bradley Drucker", "United States"),
        ("AR-10405", "Allen Rosenblatt", "United States"),
    ]

    product_rows = [
        ("OFF-BI-10004233", "Office Supplies", "Binders"),
        ("TEC-PH-10002584", "Technology", "Phones"),
        ("OFF-AP-10001563", "Office Supplies", "Appliances"),
        ("FUR-CH-10002774", "Furniture", "Chairs"),
    ]

    #Create DataFrames from the sample data
    df_orders = spark_session.createDataFrame(orders_rows, schema=orders_schema)
    df_customers = spark_session.createDataFrame(customer_rows, schema=customers_schema)
    df_products = spark_session.createDataFrame(product_rows, schema=products_schema)

    #apply the transformation functions from common.py
    df_orders_cleaned = build_enriched_orders(df_orders, df_customers, df_products)
    agg_df = build_profit_aggregate_table(df_orders_cleaned)
    by_cust = {row["customer_id"]: row.asDict() for row in agg_df.collect()}

    assert by_cust["CB-12025"]["customer_name"] == "Cassandra Brandow"
    assert by_cust["CB-12025"]["total_profit"] == pytest.approx(38.38, abs=0.005)
    assert by_cust["CB-12025"]["total_quantity"] == 5
    assert by_cust["CB-12025"]["distinct_orders"] == 1

    assert by_cust["GH-14410"]["customer_name"] == "Gary Hansen"
    assert by_cust["GH-14410"]["total_profit"] == pytest.approx(125.2, abs=0.005)
