-- Выгрузка звонков для анализа (выполняется в cleaning.py).
-- Если разметка ролей пустая или вместо неё отказ нейросети, берём сырой dialog.
SELECT uniqueid,
       call_ts,
       dialog,
       cleaned_dialog,
       CASE
           WHEN cleaned_dialog IS NULL
             OR length(cleaned_dialog) < 40
             OR cleaned_dialog LIKE 'Я не могу обсуждать эту тему%'
             OR (instr(cleaned_dialog, 'Сотрудник') = 0 AND instr(cleaned_dialog, 'Абитуриент') = 0
                 AND instr(cleaned_dialog, 'Родитель') = 0 AND instr(cleaned_dialog, 'Спикер') = 0)
           THEN 'dialog'
           ELSE 'cleaned_dialog'
       END AS source_field
FROM raw.pbx_calls_dialog
WHERE processed = 1
  AND coalesce(error, 0) = 0
  AND length(coalesce(dialog, '')) > 150
