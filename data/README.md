# CruxSearch task data

The [CruxSearch dataset](https://huggingface.co/datasets/sunminhao/CruxSearch)
contains 223 tasks. Of these, 192 have input images and 31 are text-only.
Follow the [download instructions](../README.md#quickstart) to populate this
directory. The inference and evaluation commands also accept a different
location through `--data_dir`.

```text
data/
├── benchmark.jsonl    # 223 tasks
└── images/            # 286 JPEG files
```

The loader reads all `*.jsonl` files in the directory. Each line describes one
task. Use the original `query_id` (string), `question` (string), `answer`
(string or list of acceptable answers), and `images` (list of paths relative
to this directory). The loader also accepts `imgs` as the image field.

The [task family assignments](../benchmark/cruxsearch/task_families.csv)
pair each of the 223 task IDs with its `family` field: Correction (`C`, 59),
Reduction (`R`, 53), Clue Unification (`U`, 94), or X-View Closure (`X`, 17).
Use these IDs to join predictions to the benchmark. For additional tasks,
include `family` in the task record to report family-level scores.

If there are no JSONL files, the loader reads one task per JSON file and uses the
filename stem as its ID. Keep the same task files for inference and scoring.
