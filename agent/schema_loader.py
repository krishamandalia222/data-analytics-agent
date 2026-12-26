from sqlalchemy import create_engine, inspect, text
import pandas as pd


def _validate_identifier(name: str) -> str:
    # Allow only letters, numbers, and underscores before interpolating table names
    if not name.replace("_", "").isalnum():
        raise ValueError(f"Unsafe SQL identifier: {name}")
    return name


def load_schema_context(database_url: str, sample_rows: int = 3) -> str:
    engine = create_engine(database_url)
    inspector = inspect(engine)
    tables = inspector.get_table_names()

    if not tables:
        return "No tables found in the database."

    sections: list[str] = []
    with engine.connect() as conn:
        for table in tables:
            safe_table = _validate_identifier(table)
            cols = inspector.get_columns(safe_table)
            col_lines = [f"  - {c['name']} ({c['type']})" for c in cols]

            sample_df = pd.read_sql(
                text(f"SELECT * FROM {safe_table} LIMIT :n"),
                conn,
                params={"n": sample_rows},
            )
            sections.append(
                f"TABLE: {safe_table}\n"
                f"COLUMNS:\n" + "\n".join(col_lines) + "\n"
                f"SAMPLE ROWS:\n{sample_df.to_markdown(index=False)}"
            )

    return "\n\n---\n\n".join(sections)