-- Запросы для аналитики. Удобно запускать в SQLite Viewer или DB Browser for SQLite,
-- открыв data/db/main.sqlite и подключив raw.sqlite, stg.sqlite, faq.sqlite.

-- 0. Общая статистика по выгрузке
SELECT count(*) AS calls_total,
       sum(processed) AS processed,
       sum(error) AS with_error,
       min(call_ts) AS first_call,
       max(call_ts) AS last_call,
       round(avg(length(dialog))) AS avg_len_raw,
       round(avg(length(cleaned_dialog))) AS avg_len_clean,
       sum(cleaned_dialog LIKE 'Я не могу обсуждать эту тему%') AS broken_markup
FROM raw.pbx_calls_dialog;

-- 0.1 Звонки по неделям
SELECT date(call_ts, '-6 days', 'weekday 1') AS week, count(*) AS calls
FROM raw.pbx_calls_dialog
GROUP BY 1 ORDER BY 1;

-- 1. Топ-10 тем звонков
SELECT name AS topic, n_calls, round(100 * share_calls, 1) AS pct_calls, n_questions
FROM faq.topics WHERE topic_code <> 'Z'
ORDER BY n_calls DESC LIMIT 10;

-- 2. Самые проблемные кластеры
SELECT c.name AS cluster, t.name AS topic, c.n_calls, c.avg_answer_len,
       round(100 * c.problem_rate, 1) AS pct_problem, round(100 * c.redirect_rate, 1) AS pct_redirect, c.pain
FROM faq.clusters c JOIN faq.topics t ON t.topic_code = c.topic_code
WHERE c.n_calls >= 100 ORDER BY c.pain DESC LIMIT 10;

-- 3. Где операторы отвечают не по правилам
SELECT t.name AS topic, i.question, i.operator_check, i.check_comment
FROM faq.items i JOIN faq.topics t ON t.topic_code = i.topic_code
WHERE i.operator_check IN ('неверно', 'частично') AND i.check_comment <> ''
ORDER BY i.operator_check DESC, i.n_calls DESC;

-- 4. Наполненность FAQ по темам
SELECT t.name AS topic, count(*) AS faq_items, sum(i.is_published) AS published,
       round(avg(i.confidence_score), 2) AS avg_confidence
FROM faq.items i JOIN faq.topics t ON t.topic_code = i.topic_code
GROUP BY t.name ORDER BY faq_items DESC;

-- 5. Звонки по часам (UTC -> Владивосток, +10 часов)
SELECT CAST(strftime('%H', datetime(call_ts, '+10 hours')) AS INTEGER) AS hour_vladivostok, count(*) AS calls
FROM raw.pbx_calls_dialog GROUP BY 1 ORDER BY 1;

-- 6. Кто звонит
SELECT caller_type, count(*) AS calls
FROM stg.calls WHERE is_relevant = 1 GROUP BY 1 ORDER BY 2 DESC;
