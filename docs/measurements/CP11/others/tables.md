# Generated tables author's report (tenth pass), condensed by the lead

generated_tables.py: reads the multiclass form on each side (header, p_i finite,
class_scores recomputed by the judge's own one-vs-rest arithmetic to 1e-7, the
headline their mean, property 3 once per class with the tie rule); class_missing
joins SPLIT_ERRORS; broken_rules follow the new task rule; under time order every
p_i value is compared. A tenth-pass series numbered from 2,000,000 (`--tenth N`,
default 100): k from 3 to 6; equal, unequal or "rare" shares (one class of 5 to 20
rows, on some tables only early or only late in time); written as text (some with
trailing white space), as text whose sort order differs from appearance, as whole
numbers (declared, or auto), or a pandas category; about a third carry leak columns
(y_copy exact numeric copy of the class code, y_code text code of 20/40/60 levels,
class_flag 0/1 flag of one class, after a number filled for one class only). The
series' base-recipe copies of the replaced target and the ninth-pass columns are
left out (they would copy the old target). Default run: 1,300 tables.

Proofs: no table moved (hashes of all 1,200 older default tables equal before and
after). 29 three_classes tables: 29 agree (14 multiclass results under auto: 7
time-ordered, 3 random, 4 grouped; 6 other named errors; 8 task_unsupported under
declared regression; 1 duplicate_columns). 41 ambiguous_int tables: 41 agree (27
task_ambiguous under auto; declared classification: 1 multiclass result k = 7
time-ordered compared prediction by prediction, 1 too_few_groups; 12 regression).
100 tables of the new series: 100 agree, 0 fail (52 results on each side: 20
time-ordered, 18 random, 14 grouped; 48 named errors, same on both sides, among them
class_missing 7, too_few_rows 7, task_ambiguous 7). Tables 0-99: identical outcome
to the unmodified tool. Mutated copies of the 52 multiclass results (reversed
columns, weighted mean, binary form, class dropped, positive_class set, metric
roc_auc, class_scores reversed, n_holdout off by one, a p_0 moved under time order)
were all caught. No disagreement between the application and the reference found
in 270 tables.
