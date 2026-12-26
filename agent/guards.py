import re

FORBIDDEN_SQL = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|REPLACE|GRANT|REVOKE|ATTACH|DETACH|PRAGMA|COPY)\b",
    re.IGNORECASE,
)


def validate_read_only_sql(sql: str) -> tuple[bool, str]:
    # Strip comments first so hidden mutations cannot bypass checks
    cleaned = re.sub(r"--.*?$", "", sql, flags=re.MULTILINE)
    cleaned = re.sub(r"/\*.*?\*/", "", cleaned, flags=re.DOTALL).strip()

    if not cleaned:
        return False, "Empty SQL query."

    # Block stacked queries like "SELECT 1; DROP TABLE orders;"
    statements = [s.strip() for s in cleaned.split(";") if s.strip()]
    if len(statements) > 1:
        return False, "Multiple SQL statements are not allowed."

    stmt = statements[0]
    if not re.match(r"^(SELECT|WITH)\b", stmt, re.IGNORECASE):
        return False, "Only SELECT or CTE (WITH) queries are allowed."

    if FORBIDDEN_SQL.search(stmt):
        return False, "Query contains forbidden write/DDL operations."

    return True, stmt


def enforce_row_limit(sql: str, max_rows: int = 200) -> str:
    if re.search(r"\bLIMIT\b", sql, re.IGNORECASE):
        return re.sub(
            r"\bLIMIT\s+(\d+)",
            lambda m: f"LIMIT {min(int(m.group(1)), max_rows)}",
            sql,
            flags=re.IGNORECASE,
        )
    return f"{sql} LIMIT {max_rows}"