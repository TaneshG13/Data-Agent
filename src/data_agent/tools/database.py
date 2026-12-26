"""PostgreSQL connectivity, schema introspection, and read-only SQL execution."""

import re
from typing import Any, Optional

import psycopg2
from psycopg2 import sql

from data_agent.config import get_db_config_from_env


READONLY_FORBIDDEN_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|GRANT|REVOKE|COPY|VACUUM|REINDEX|CLUSTER|CALL|DO)\b",
    re.IGNORECASE,
)


def _strip_sql_comments_and_strings(query: str) -> str:
    """Remove string literals and comments so keyword checks don't false-positive on values."""
    cleaned = re.sub(r"--.*?$", " ", query, flags=re.MULTILINE)
    cleaned = re.sub(r"/\*.*?\*/", " ", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"'(?:''|[^'])*'", "''", cleaned)
    return cleaned


def validate_readonly_sql(query: str) -> tuple[bool, str]:
    """Verify a SQL statement is a single read-only SELECT / WITH / EXPLAIN / SHOW query."""
    stripped = (query or "").strip()
    if not stripped:
        return False, "SQL query cannot be empty."

    body = stripped[:-1].strip() if stripped.endswith(";") else stripped
    scrubbed = _strip_sql_comments_and_strings(body)
    if ";" in scrubbed:
        return False, "Multiple SQL statements are not allowed."

    first_token_match = re.match(r"^\s*([a-zA-Z]+)", scrubbed)
    if not first_token_match:
        return False, "Invalid SQL syntax."

    first_token = first_token_match.group(1).upper()
    if first_token not in {"SELECT", "WITH", "EXPLAIN", "SHOW"}:
        return False, f"Only read-only queries (SELECT, WITH, EXPLAIN, SHOW) are permitted, got {first_token}."

    forbidden = READONLY_FORBIDDEN_PATTERN.search(scrubbed)
    if forbidden:
        return False, f"Unsafe SQL keyword detected: {forbidden.group(1).upper()}."

    return True, "Read-only query validated."


class DatabaseUtil:
    """PostgreSQL utility for schema inspection and safe SQL execution."""

    def __init__(self, db_config: Optional[dict[str, Any]] = None):
        self.db_config = db_config or get_db_config_from_env()
        try:
            self.connection = psycopg2.connect(**self.db_config)
        except Exception as exc:
            print(f"Error connecting to the database: {exc}")
            self.connection = None

    def _close(self, cursor: Optional[Any], connection: Optional[Any]) -> None:
        if cursor:
            try:
                cursor.close()
            except Exception:
                pass
        if connection:
            try:
                connection.close()
            except Exception:
                pass
        self.connection = None

    def schema_details(self, schema_name: str = "public") -> str:
        """Return a formatted text summary of tables, columns, and 5 sample rows."""
        if self.connection is None:
            return "Error fetching schema details: Database connection is not available."

        connection = self.connection
        cursor = connection.cursor()
        schema_info_context = f"Database Schema: {schema_name}\n"

        try:
            cursor.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = %s ORDER BY table_name;",
                (schema_name,),
            )
            tables_list = cursor.fetchall()

            for (table_name,) in tables_list:
                schema_info_context = f"{schema_info_context}\nTable: {table_name}\n"

                cursor.execute(
                    "SELECT column_name, data_type FROM information_schema.columns "
                    "WHERE table_schema = %s AND table_name = %s ORDER BY ordinal_position;",
                    (schema_name, table_name),
                )
                for column_name, data_type in cursor.fetchall():
                    schema_info_context = (
                        f"{schema_info_context}  Column: {column_name}, Data Type: {data_type}\n"
                    )

                sample_query = sql.SQL("SELECT * FROM {}.{} LIMIT 5;").format(
                    sql.Identifier(schema_name),
                    sql.Identifier(table_name),
                )
                cursor.execute(sample_query)
                sample_data = cursor.fetchall()
                schema_info_context = f"{schema_info_context}  Sample Data:\n"
                for row in sample_data:
                    schema_info_context = f"{schema_info_context}    {row}\n"

        except Exception as exc:
            print(f"Error fetching schema details: {exc}")
            schema_info_context = f"Error fetching schema details: {exc}"
        finally:
            self._close(cursor, connection)

        return schema_info_context

    def get_structured_schema(self, schema_name: str = "public") -> dict[str, Any]:
        """Return structured schema metadata (tables, columns, counts, sample rows) for UI consumption."""
        if self.connection is None:
            raise ConnectionError("Database connection is not available.")

        connection = self.connection
        cursor = connection.cursor()
        tables: list[dict[str, Any]] = []

        try:
            cursor.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = %s AND table_type = 'BASE TABLE' ORDER BY table_name;",
                (schema_name,),
            )
            table_names = [row[0] for row in cursor.fetchall()]

            for table_name in table_names:
                cursor.execute(
                    "SELECT column_name, data_type, is_nullable "
                    "FROM information_schema.columns "
                    "WHERE table_schema = %s AND table_name = %s "
                    "ORDER BY ordinal_position;",
                    (schema_name, table_name),
                )
                columns = [
                    {
                        "name": col_name,
                        "type": data_type,
                        "nullable": is_nullable == "YES",
                    }
                    for col_name, data_type, is_nullable in cursor.fetchall()
                ]

                count_query = sql.SQL("SELECT COUNT(*) FROM {}.{};").format(
                    sql.Identifier(schema_name),
                    sql.Identifier(table_name),
                )
                cursor.execute(count_query)
                row_count = int(cursor.fetchone()[0])

                sample_query = sql.SQL("SELECT * FROM {}.{} LIMIT 5;").format(
                    sql.Identifier(schema_name),
                    sql.Identifier(table_name),
                )
                cursor.execute(sample_query)
                col_headers = [desc[0] for desc in cursor.description] if cursor.description else []
                raw_rows = cursor.fetchall()
                sample_rows = [
                    [
                        None
                        if val is None
                        else val
                        if isinstance(val, (int, float, bool, str))
                        else str(val)
                        for val in row
                    ]
                    for row in raw_rows
                ]

                tables.append(
                    {
                        "name": table_name,
                        "row_count": row_count,
                        "columns": columns,
                        "sample_columns": col_headers,
                        "sample_rows": sample_rows,
                    }
                )

            return {"schema": schema_name, "tables": tables}
        finally:
            self._close(cursor, connection)

    def execute_sql(self, query: str) -> Optional[str]:
        """Execute a SQL query and return stringified rows (used by SQL Analyst agent)."""
        if self.connection is None:
            return "Error executing query: Database connection is not available."

        connection = self.connection
        cursor = connection.cursor()
        try:
            cursor.execute(query)
            result = cursor.fetchall()
            connection.commit()
            return str(result)
        except Exception as exc:
            print(f"Error executing query: {exc}")
            try:
                connection.rollback()
            except Exception:
                pass
            return None
        finally:
            self._close(cursor, connection)

    def execute_readonly_query(self, query: str, max_rows: int = 200) -> dict[str, Any]:
        """Execute a validated read-only SQL query and return structured columns and rows."""
        is_valid, reason = validate_readonly_sql(query)
        if not is_valid:
            raise ValueError(reason)

        if self.connection is None:
            raise ConnectionError("Database connection is not available.")

        connection = self.connection
        cursor = connection.cursor()
        try:
            cursor.execute("BEGIN READ ONLY;")
            cursor.execute(query)
            if cursor.description is None:
                connection.rollback()
                return {"columns": [], "rows": [], "row_count": 0, "truncated": False}

            columns = [desc[0] for desc in cursor.description]
            fetched = cursor.fetchmany(max_rows + 1)
            truncated = len(fetched) > max_rows
            rows_slice = fetched[:max_rows]
            rows = [
                [
                    None
                    if val is None
                    else val
                    if isinstance(val, (int, float, bool, str))
                    else str(val)
                    for val in row
                ]
                for row in rows_slice
            ]
            connection.rollback()
            return {
                "columns": columns,
                "rows": rows,
                "row_count": len(rows),
                "truncated": truncated,
            }
        except Exception:
            try:
                connection.rollback()
            except Exception:
                pass
            raise
        finally:
            self._close(cursor, connection)

    def health_check(self) -> dict[str, Any]:
        """Check database connectivity and return server version and table count."""
        if self.connection is None:
            return {"connected": False, "error": "Unable to connect to PostgreSQL"}

        connection = self.connection
        cursor = connection.cursor()
        try:
            cursor.execute("SELECT version();")
            version = cursor.fetchone()[0]
            cursor.execute(
                "SELECT COUNT(*) FROM information_schema.tables "
                "WHERE table_schema = 'public' AND table_type = 'BASE TABLE';"
            )
            table_count = int(cursor.fetchone()[0])
            return {
                "connected": True,
                "database": self.db_config.get("dbname"),
                "host": self.db_config.get("host"),
                "port": self.db_config.get("port"),
                "table_count": table_count,
                "version": version.split(",")[0] if version else "",
            }
        except Exception as exc:
            return {"connected": False, "error": str(exc)}
        finally:
            self._close(cursor, connection)
