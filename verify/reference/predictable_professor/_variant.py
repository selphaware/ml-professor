"""Which named fault this copy carries. None is the known-good reference.

A fixture builder overwrites this file in its own copy with one value; every
other line of the package stays the same.

Two hundred and six faults in all: seventy-six the gate's self-test proves a check
catches (F1 to F67, with the forms F6b, F6c, F6d, F7b, F7c, F7d, F8b, F12b and F14b), and
one hundred and thirty that only the test suite is relied on for (M1 to M130).

"F1" .. "F10" the gate's failure modes (spec.md section 8). The gate's
              self-test proves a check catches each.
    F9   the rule on copies is never applied: a table whose holdout rows have
         copies among the training rows runs with no error (D49)
    F10  the entity column is declared and reported, and the rows are split
         one by one all the same: an entity has rows on both sides (D57)
"F6b" "F6c" "F6d" "F7b" "F7c" "F7d" "F8b"
              the other forms of F6, F7 and F8 (D46, D50, D57, D58), each with a
              gate fixture of its own, so that every gate check that names a
              failure mode is seen to fail on one. The test suite must catch
              them too.
    F6b  a column is lost from the accounting: a constant column is dropped
         with no record
    F6c  a model family is lost from the models table: only the family of the
         chosen configuration is listed
    F6d  data rows longer than the header are read silently, with no error
    F7b  a time column that is not ISO 8601 is parsed leniently, so a
         day-first date runs on the wrong order
    F7c  whole-number time keys are always read as 64-bit floats, so distinct
         instants above 2**53 become one timestamp (D50)
    F7d  a table with a date column and no word from the caller about time
         order is split at random, with a warning, where it should stop (D58).
         Since D63 every table stops there; this copy still lets through the
         one that holds dates
    F8b  with the entity column declared under time order, the headline is
         still scored against the training mean alone (D57)
"F11" .. "F14" the failure modes of the sixth pass (D62 to D66), each with a gate
              dataset or run and a check that names it.
    F11  a statement the caller did not make is assumed: with nothing said
         about time order, or about entities, the run goes ahead as if
         `False` had been passed (D63)
    F12  `duplicates="group"` forms its sets with the target: rows that agree
         in every feature and differ in class are kept apart, so a held-out
         set has only its opposite class among the training rows (D62)
    F13  the grouped holdout takes the units in seed order until they hold a
         quarter, so one large unit drawn early makes it far more (D64)
    F14  a column of dates written as whole numbers, YYYYMMDD, is a numeric
         feature and nothing says that the table holds dates (D66)
"F12b" "F14b" "F15"
              the failure modes of the seventh pass (D69, D70, D72): the other
              forms of F12 and F14 that the sixth review found by adding one
              column and changing one cell, and the fast profile's cap.
    F12b with `duplicates="group"`, when the leak screen has excluded a
         column, only the rows that are copies, target and all, are counted:
         combinations of the features that are left are on both sides of
         the split and the run goes ahead (D69)
    F14b every value of a column of dates written YYYYMMDD must read as a
         date, as built in the sixth pass: one sentinel cell, and the column
         is a numeric feature again (D69, D72)
    F15  with an entity column the fast profile's cap takes the entities in
         an order drawn from the seed, whatever their size: one larger than
         the cap, or one of a quarter or more of the rows that is drawn
         late, is left out, and only the row count says so (D70, D72)
"F16" .. "F22" one broken copy for each of the seven gate checks that gave a
              reason in place of a failure mode and had never been seen to
              fail (D64, D71). Each is the fault its own check's message
              tells a builder to look for.
    F16  the positive class is inverted: the probability handed on, scored
         and written is the other class's, so skill that is there is
         reported as far below zero
    F17  squared error is read as higher-is-better, so the configuration
         with the worst cross-validation score is chosen
    F18  a column of dates under `time_col=False` gets no
         `date_column_undeclared` warning
    F19  the result object is not the file: `ProfileResult.headline` holds
         rounded numbers
    F20  a part of the output is missing: the limitations statement is empty
    F21  a clock value is written outside `meta.timing`, so two identical
         runs differ
    F22  the resamples are drawn from a stream that depends on the number of
         cores, so the interval differs between `n_jobs` 1 and 4
"F23" .. "F28" the failure modes of the eighth pass (D73, D74, D76): what the
              judge's two other tools found on their first run, each with a gate
              dataset or run and a check that names it.
    F23  under time order with no entity column, the previous-value baseline is
         scored only when the timestamps are unique, as it was: one repeated
         row leaves the training mean as the only baseline, and a random walk
         looks almost perfectly predictable
    F24  the leak screen reads a column with its tree alone: a rescaled copy
         of a trending target is kept under time order, where a tree cannot
         follow the target beyond the range it was fitted on
    F25  no training row is set aside from the leak screen and every row is
         scored: one extreme target cell switches the screen off, and a copy of
         the target stays a feature
    F26  the largest row's share is taken of the absolute errors, not of the
         squared errors: the number reported is not the share of the score
    F27  the id-like rule for whole numbers is D19's clause alone: an
         identifier becomes a feature when the rows are shuffled
    F28  under the grouped scheme the choice between configurations is made
         however few rows the folds outside one large unit validate on
"F29" .. "F35" the failure modes of the ninth pass (D77, D78, D80), each with a gate
              run and a check that names it.
    F29  the statement of what the headline rests on is not of a shuffle of the
         holdout: each column's holdout values are left in place, so every fall
         is zero and the list names nothing
    F30  a headline skill of 0.98 or more carries no `near_perfect_headline`
         warning
    F31  columns that are copies of one another are shuffled one at a time:
         each shows a part of the fall they share
    F32  the leak screen does not read a column by its levels: a coded copy of
         the target, its labels in random order, is kept
    F33  the order reading puts rows of equal column value in the target's
         order, as D76 built it: a column of noise with repeated values is
         warned about
    F34  where more training rows are marked than may be set aside, rule 2
         scores every row, as D74 had it: a copy of the target with five cells
         changed by a large amount is kept
    F35  under time order a holdout of half of the rows or more is not named
"F36" .. "F42" the failure modes of the tenth pass (D85, D88): multiclass
              classification, each with a gate run and a check that names it.
    F36  the multiclass headline weights each class by its share of the holdout
         rows, not equally, and is still called `roc_auc_ovr`; fold scores and
         resamples are weighted the same way
    F37  the probability columns of a multiclass run are reversed along the
         class axis as soon as a model hands them back, so they are out of
         class order wherever they are read: the score and the written columns
    F38  a class under the floor of 10 rows is dropped with its rows, in
         silence (they are counted as rows with no target), and the run goes
         ahead on the other classes
    F39  the leak screen reads a multiclass column by the average over the
         classes alone: a column that gives one class away is not named
    F40  the missing-by-class rule compares the first two classes only: a
         column filled in only for the third class is kept
    F41  a class with no row in the holdout does not stop the run: it is left
         out of the average, and of `class_scores`, in silence
    F42  a multiclass run writes `row,y_true,y_pred` with the probability of
         the second class only, so the headline cannot be recomputed
"F43" .. "F48" the failure modes of the eleventh pass (CP12, D90): a caller's
              override of column roles, each with a gate run and a check that names it.
    F43  `roles` is written to `input.roles` and to the column records, and the
         column a caller excluded still reaches the models
    F44  a column kept by the override gets a null `leak_rule` and no warning:
         the screen's verdict is lost
    F45  one `"feature"` override switches the leak screen off for every column
    F46  a `"feature"` override is recorded and not applied at step 5: rules 2a
         and 8b are still asked, and a column they exclude stays excluded with no
         error
    F47  a `"feature"` override is honoured whatever the other rules say: a date
         column in text becomes a categorical feature (a numeric column the
         rules exclude, a numeric feature)
    F48  a key of `roles` that is no column is dropped in silence
"F49"        the failure mode of the review of the eleventh pass (CP12 section 11, D91)
    F49  a forced-in identifier hides the copies and nothing says so: no
         `copies_rule_bypassed` warning is ever raised, and a table with every row
         written twice finishes with recall reported as skill, in silence
"F50" .. "F56" the failure modes of the twelfth pass (CP13, D67, D75, D92): the caller's
              list of model families, the iteration cap and the `network` family, each
              with a gate run and a check that names it.
    F50  `models` is written to `input.models` and not applied: the profile's
         default families all run
    F51  a default family is left out and nothing says so: no
         `default_family_left_out` warning
    F52  a fit stops at the cap and nothing says so: no `not_converged` warning
         is ever raised
    F53  under the fast profile a family it does not have is dropped in silence
         and the run goes ahead without it
    F54  the `network` family is listed and never really fitted: its
         configurations are built as the linear model's (a logistic regression
         with C 1.0, or a ridge regression with alpha 1.0), and the tool's loop
         is never entered
    F55  in a regression the network's predictions are never turned back from the
         standardised target (step 6 of CP13 section 4): they are written and scored
         on the wrong scale
    F56  the network ignores the seed (`random_state=None` for the estimator and for
         the inner tenth): two identical calls differ
"F57"        the failure mode of the review of the twelfth pass (CP13 section 10, D93)
    F57  the network's stopping rule reads accuracy on the inner rows, not the loss: the
         same loop and the same inner tenth, but a pass is the best so far when the
         share of inner rows classed rightly is higher by more than 0.0001 (a
         classification only). On a rare class no pass beats the first
"F58" .. "F67" the failure modes of the fifteenth pass (CP17, D108 to D111): the caller's
              parameters and folds, the `lasso` and the `svm`, each with a gate run and a
              check that names it.
    F58  `params` is read and written to `input.params` and not applied: the family's
         usual settings run
    F59  the settings are listed in the models table and never reach the estimator, which
         is fitted with the tool's defaults
    F60  the end of a range is left out: 0.1 to 0.3 by 0.1 is two values, not three
    F61  `folds` is written to `input.folds` and five folds run all the same
    F62  the number of folds moves what it may not: the seed of the holdout depends on it
         and the leak screen reads the caller's folds, so the same table has another
         holdout, another verdict and another headline
    F63  of the settings asked for, the one that does best on the holdout is taken: the
         headline is the best of many tries on the rows it is scored on
    F64  the `lasso` family is listed and a ridge penalty is fitted: no column is left out
    F65  in a regression the svm's predictions are never turned back from the
         standardised target
    F66  a fit of the svm used a draw of its rows and nothing says so: no
         `svm_rows_drawn` warning
    F67  `params` sets a family that does not run, and it is dropped in silence
"M1" .. "M51" small faults that no gate check is relied on to catch (D39, D46,
              D52, D57, D62 to D66, D69 to D76). They exist for the test
              suite: verify/mutation_check.py proves a test fails on each.
    M1  the final fit's imputation and scaling statistics are learned from
        training and holdout rows together
    M2  one-hot levels are learned from every row of the table in every fit
    M3  the leak screen's trees are fitted on rows that include the holdout,
        and the missing-by-class rule counts every row
    M4  the block bootstrap draws timestamps independently and still reports
        `bootstrap_blocks`
    M5  the permutation p-value counts shuffles strictly greater than the
        observed skill
    M6  a prediction that is not finite is scored and written as it is, where
        it should fail its configuration (D44)
    M7  the fast profile's own error is never raised: too few timestamps under
        the row cap is always the ordinary `too_few_rows` (D46)
    M8  the interval is the 5th to the 95th percentile of the resamples, and
        `interval_level` still says 0.95
    M9  the leak screen forgets the previous-value baseline, so the lag of a
        persistent series is excluded as a leak
    M10 the fast profile keeps the first 2,000 usable rows of the file, not a
        sample drawn from the seed
    M11 `cv_std` is the population deviation of the fold scores, not the
        sample deviation
    M12 in a resampled ROC AUC, tied predictions do not share their rank
    M13 `n_imputed` is counted over every loaded row, not over the rows that
        reach a model
    M14 an object column is read a second time, over the rows that will be
        used only: an odd cell in a row that is dropped for another column's
        empty cell is never seen (the fourth review, finding 1)
    M15 with an entity column, the holdout is whole entities but the folds are
        cut through them
    M16 under time order with an entity column, the leak screen forgets each
        entity's previous value, so the lag of a persistent panel is excluded
        as a leak
    M17 with an entity column, the fast profile's cap keeps a sample of rows,
        whatever their entity
    M18 the check that no number of the output is infinite or not-a-number
        covers five parts of the document, not every part (finding 4)
    M19 a panel with no declared entity column and an autocorrelated target
        goes ahead with a warning, where it should stop and ask (D58). Since
        D63: under a time column, nothing said about entities is read as
        `group_col=False`, whatever the table holds
    M20 the infinite cells of the target and of the time column are left out
        of `n_infinite` in their column records (finding 3)
    M21 under the grouped scheme the bootstrap draws rows one by one and still
        reports `bootstrap_groups`
    M22 with `duplicates="group"` the copies are found and counted, and the
        split is made row by row all the same
    M23 the panel warning's cut-off is 0.8, the value abandoned in D23, not 0.5
    M24 with both statements unsaid, the message asks for time order only, so
        the caller needs a second failed call to learn of the other (D63)
    M25 with `duplicates="group"` the sets are formed on the features, and the
        count of rows still reads the target: it counts exact copies (D62)
    M26 the grouped holdout is completed by the smallest unit passed over, and
        nothing it can spare goes back to the training rows (D64)
    M27 a unit of a quarter or more that is kept among the training rows gets
        no warning; only the one that is the holdout is named (D66)
    M28 dates written as eight digits of text are refused as the time column,
        though the same column is excluded as a date (D66)
    M29 the id-like rule is asked before the date-number rule: one row a day
        in date order is `id_like`, and nothing says the table holds dates
    M30 the count of step 8a is made on the features alone, like the sets of
        `duplicates="group"`: a holdout row counts as having a copy when a
        training row agrees in every feature, whatever its target (D62)
    M31 the date rule counts cells, not distinct values: 95% of the cells
        must read as dates, so a sentinel in a third of the rows makes the
        column a number again (D69, D72)
    M32 as the time column, a value that is no date among dates written
        YYYYMMDD is ordered as the number it is: no stop (D69)
    M33 the stop under `duplicates="group"` after a removed leak keeps the
        threshold of the copies rule, more than 1% and at least ten rows:
        a few combinations on both sides pass (D72)
    M34 the fast profile's stop for a large entity is raised where the full
        profile would stop too, in place of the full profile's own error
    M35 only an entity of more rows than the cap stops the fast profile; one
        of a quarter or more of the rows that fits is left to the draw
        (D70 as first worded; D72)
    M36 the `date_column_undeclared` warning carries the caveat of the
        random scheme under the grouped scheme too (the sixth review,
        finding 5)
    M37 the `same_features_grouped` warning does not say what
        `duplicates="group"` measures (D69)
    M38 one `fold_not_scored` record for the run, however many folds were
        not scored (D72)
    M39 a row with a cell that cannot be hashed is never counted as a repeat:
        `input.duplicate_rows` is 0 on such a table (D72)
    M40 at repeated timestamps the previous value is the target of the last
        row of the timestamp before, not the mean of its rows (D74)
    M41 the screen's line is fitted by least squares: one cell far off in a
        copy of the target turns it, and the copy is kept under time order
    M42 the rows the screen sets aside are left out of its sums only: they
        stay among each fold's training rows, so one target cell of 999999
        still shifts every fold's mean and every column is excluded
    M43 the order reading of the warning tier has no second condition: the
        lag of a series that only rises is warned about (D76)
    M44 the order reading excludes the column, where it may only warn (D76)
    M45 over the selection folds the largest row's share is reported for the
        chosen configuration only: a cell that ruins another configuration,
        and with it the choice, is not named (D74)
    M46 the extreme-value warning compares the gap with the whole range of
        the other values, not with the spread of the ten values after it: -999
        in a column of about 50, spread 10, is not named
    M47 in a classification the screen reads a column with its tree alone: an
        exact copy of the class is kept when a fold's training rows hold fewer
        than five rows of one class
    M48 the no-choice rule of the grouped scheme asks only for a fold of fewer
        than 50 training rows, whatever it validates on: a small table with
        even folds gets no choice either (D74)
    M49 under time order the rows of a fit are handed over in file order, not
        in time order (D74 point 4)
    M50 the identifier's second clause asks for every value to be distinct:
        one repeated row makes a shuffled identifier a feature (D74)
    M51 the panel warning names the training mean whatever baseline the run
        used (D74)
"M52" .. "M69" small faults of the ninth pass (D77, D78, D80).
    M52 the shuffles of the statement are drawn from a stream that depends on
        the number of cores
    M53 a column that reached no model is given a statement as well
    M54 the list takes the largest falls whatever their size: it has no floor
    M55 among equal falls the list goes by name, not by file order
    M56 copies are columns whose values are the same as loaded: a rescaled
        copy, the same column as the models receive it, is shuffled alone
    M57 the near-perfect warning is raised in a classification only: a
        regression's near-perfect headline carries none
    M58 in the reading by levels a level that a fold's training rows do not
        hold is given the baseline's prediction and scored (CP10 as first worded)
    M59 the reading by levels has a value on any number of scored rows
    M60 whether a numeric column is read by its levels is counted over every
        row split, not over the training rows
    M61 the `suspected_leak` message of a column read by its levels does not
        say to declare it as `group_col`
    M62 the order reading takes one point for each distinct value, the mean
        target of its rows, in place of every pair of rows
    M63 where more training rows are marked than may be set aside, rule 2
        leaves its rows unscored and is not read against the fold's training
        median
    M64 only a time-ordered holdout above one half of the rows is named, not
        one of one half
    M65 the console summary prints nothing for the list when it is empty
    M66 a model that cannot predict a shuffled matrix stops the run
    M67 the floor of the list is 0.05 alone, whatever the headline's
        uncertainty (D80 point 1)
    M68 where the headline skill has no interval, the floor of the list is
        0.05 alone: no stand-in (D80 point 1)
    M69 a negated copy of a column is not a copy of it, and is shuffled alone
        (D80 point 4)
"M70" .. "M81" small faults of the tenth pass (D85, D88): multiclass.
    M70 under the grouped scheme a unit whose rows are split equally between
        classes counts with the earlier class, not the later
    M71 the grouped holdout is drawn for the units of the first two classes
        only; the units of every later class stay in training
    M72 with three or more classes the direct reader is still a tree of one
        split: an exact numeric copy of a class with fewer than five rows in a
        fold, which the reading by levels cannot read, is kept
    M73 with three or more classes no column is read by its levels: the class
        written as a code of many levels is kept
    M74 a resample of the holdout that lacks a class is scored over the
        classes it holds, not left out
    M75 `small_holdout` counts the holdout rows of the second class, not of the
        rarest
    M76 a fold whose validation rows lack a class is scored over the classes
        it holds
    M77 a `predict_proba` with fewer columns than classes does not fail its
        configuration: the missing columns are read as zero
    M78 the class codes handed to the models follow the order in which the
        classes first appear, not sorted order
    M79 the console summary prints no `per class:` line
    M80 the class reading's warning names the first class in class order, not
        the class the column tells apart
    M81 the multiclass p-value is computed from the first class against the
        rest alone
"M82" .. "M93" small faults of the eleventh pass (CP12, D90): the override of
              column roles.
    M82 `input.roles` holds the keys in the order they were passed, not in the
        order of the table's columns
    M83 a column the rules exclude anyway, named `"excluded"` by the caller, gets
        the reason `excluded_by_caller`: the tool's own reason is lost
    M84 a whole-number identifier forced in gets no `role_overridden` warning
    M85 for a column named `"feature"`, rule 6b is not asked either: a text
        identifier becomes a categorical feature, where the run must stop with
        `role_override_refused`
    M86 `role_override_refused` is raised before the statements are asked for:
        with `time_col=None` the error is `role_override_refused`, not
        `time_order_undeclared`
    M87 a key of `roles` that equals the target is dropped in silence, where it
        is an `InputError`
    M88 the command line cuts `--role` at the first equals sign
    M89 a column kept by the override also gets a `suspected_leak` warning
    M90 under `duplicates="group"`, a column kept by the override still causes
        the stop of D69
    M91 the copies of step 8a are still compared in a column the caller
        excluded: rows that are copies in every feature are not counted when
        they differ in it
    M92 a `role_overridden` warning is raised for every column named
        `"feature"`, whether or not the override changed its role
    M93 a role is compared without regard to case: `"Feature"` is accepted
"M94" .. "M98" small faults of the review of the eleventh pass (CP12 section 11, D91).
    M94 under `duplicates="group"` the sets are still formed with a column the
        caller excluded: rows that agree in every feature and differ in it are
        kept apart
    M95 `copies_rule_bypassed` is raised whenever a feature is an overruled
        column, whether or not the second count meets the rule: a table with no
        repeated rows carries it
    M96 a column of date numbers forced in gets no `date_column_undeclared`
        warning under `time_col=False`
    M97 `input.roles` of the result object (`to_dict()`) holds the caller's own
        objects: a value that is a `str` subclass stays one
    M98 the second count of `copies_rule_bypassed` is made without the target:
        holdout rows that agree with a training row in the features and differ
        in the target are counted as copies
"M99" .. "M108" small faults of the twelfth pass (CP13, D67, D75, D92).
    M99  the families run in the order they were passed, not in the fixed order:
         the models table, `input.models` and the tie-break follow the caller's
         order
    M100 a name of `models` that is no family is dropped in silence, where it is
         an `InputError`
    M101 `max_iter` is written to `input.max_iter` and not handed to the logistic
         regression, which keeps 1000
    M102 the network's regression target is standardised with the mean and
         deviation of every usable row, not of the rows of each fit (step 1)
    M103 `not_converged` names every configuration of a family that has a cap
         (linear in a classification, network; since CP17 lasso too), whether or not its
         fits reached it
    M104 scikit-learn's `ConvergenceWarning` still reaches the caller's Python
         `warnings`
    M105 `default_family_left_out` is raised whenever `models` is passed, also
         when every default family is named
    M106 a bare text is read as a list: `models="linear"` is accepted
    M107 `max_iter=True` is accepted as 1
    M108 under the seam the caller's `models` still decides: the built-in
         families it names replace the seam's
"M109" .. "M112" small faults of the review of the twelfth pass (CP13 section 10, D93).
    M109 the network keeps the weights of its last pass, not of the pass with the
         lowest inner loss
    M110 the inner tenth is not held out: every row of the fit is handed to each
         pass, and the tenth is scored after it was trained on
    M111 in a classification the inner tenth is drawn without regard to class (no
         `stratify`)
    M112 `not_converged` is never raised for the network: only scikit-learn's own
         warning is read, and the loop raises none
"M113"        the small fault of the fourteenth pass (CP15, D99): linear algebra is
         given no limit on its threads
"M114" .. "M130" small faults of the fifteenth pass (CP17, D108 to D111).
    M114 a family's settings are laid out in the order the caller's mapping has its
         parameters, not in the fixed order: the table, `input.params` and the tie-break
         follow the caller's order
    M115 a parameter the family does not have is dropped in silence, where it is an
         `InputError`
    M116 a value is handed to the estimator as it was given, whatever it is: a value the
         parameter does not take fails its configurations in place of stopping the call
    M117 `folds` takes 1 and `True`, and runs two folds
    M118 the leak screen reads the caller's folds, not its own five: with two or with
         twenty a column can be excluded that is not with five, or the other way about
    M119 a parameter the family has only in the other task is dropped in silence once the
         task is decided
    M120 the lasso reads the target of a regression as it is: what `alpha` means depends
         on the unit the target is written in
    M121 the svm's target is standardised with the mean and deviation of every usable row,
         not of the rows of each fit (step 1)
    M122 the svm's draw of its rows takes no notice of the class: a rare class can be left
         out of a fit
    M123 the svm keeps the first `max_rows` rows of a fit, not a draw
    M124 two classes' svm scores go through a logistic: where they are large it runs into 0
         and 1, and rows in order become ties
    M125 a value given twice for one parameter runs twice
    M126 of more than a thousand settings the first thousand run, in silence
    M127 the lasso keeps an iteration cap of 1000, whatever `max_iter` is
    M128 `input.params` holds what the caller passed, a range as it was written, and not
         the values that ran
    M129 on the command line a parameter given twice keeps the last of the two, where it is
         refused
    M130 a line with no penalty (`linear.alpha` 0) is fitted by `Ridge`: where a category's
         columns add up to the constant its weights are not determined and can be 1e14
"""
BROKEN = None
