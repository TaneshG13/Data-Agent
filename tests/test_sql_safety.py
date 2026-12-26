"""Tests for read-only SQL validation and adversarial query rejection."""

import pytest

from data_agent.tools.database import validate_readonly_sql


@pytest.mark.parametrize(
    "query",
    [
        "SELECT * FROM public.users LIMIT 5;",
        "WITH cte AS (SELECT user_id FROM public.users) SELECT * FROM cte",
        "SELECT * FROM public.ratings WHERE comment = 'Do not DROP or DELETE'",
        "EXPLAIN SELECT COUNT(*) FROM public.rides",
        "SHOW search_path;",
    ],
)
def test_validate_readonly_sql_accepts_safe_queries(query):
    ok, _ = validate_readonly_sql(query)
    assert ok is True


@pytest.mark.parametrize(
    "query",
    [
        "",
        "   ",
        "DELETE FROM public.users WHERE user_id = 1;",
        "DROP TABLE public.users;",
        "INSERT INTO public.users VALUES (999, 'a', 'b', 'e', 'p', 'c', 'pr', 'rider', '2026-01-01', true);",
        "UPDATE public.users SET is_active = false;",
        "SELECT 1; DROP TABLE public.users;",
        "TRUNCATE TABLE public.rides;",
        "ALTER TABLE public.users ADD COLUMN foo TEXT;",
    ],
)
def test_validate_readonly_sql_rejects_unsafe_queries(query):
    ok, reason = validate_readonly_sql(query)
    assert ok is False
    assert reason
