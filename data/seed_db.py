from pathlib import Path
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

DB_PATH = Path(__file__).resolve().parent / "sample_analytics.db"
ENGINE = create_engine(f"sqlite:///{DB_PATH}")


def seed() -> None:
    rng = np.random.default_rng(42)

    # 1. Customers table (realistic RFM-style columns)
    customers = pd.DataFrame({
        "customer_id": range(1, 51),
        "region": rng.choice(["West", "East", "North", "South"], size=50),
        "segment": rng.choice(["Retail", "SMB", "Enterprise"], size=50, p=[0.6, 0.25, 0.15]),
        "signup_date": pd.date_range("2025-01-10", periods=50, freq="6D").strftime("%Y-%m-%d"),
    })

    # 2. Orders table (with an intentional outlier and some refunds/cancellations)
    order_dates = pd.date_range("2026-01-01", periods=300, freq="D")
    orders = pd.DataFrame({
        "order_id": range(1001, 1301),
        "customer_id": rng.integers(1, 51, size=300),
        "order_date": rng.choice(order_dates, size=300),
        "status": rng.choice(["completed", "refunded", "cancelled"], size=300, p=[0.85, 0.10, 0.05]),
        "amount": np.round(rng.lognormal(mean=4.2, sigma=0.6, size=300), 2),
    })
    # Inject one obvious high-value outlier so testing Step 9 (outlier explanation) is easy
    orders.loc[0, "amount"] = 18500.00
    orders.loc[0, "status"] = "completed"

    with ENGINE.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS orders"))
        conn.execute(text("DROP TABLE IF EXISTS customers"))
        customers.to_sql("customers", conn, index=False)
        orders.to_sql("orders", conn, index=False)

    print(f"Seeded {DB_PATH} with {len(customers)} customers and {len(orders)} orders.")


if __name__ == "__main__":
    seed()