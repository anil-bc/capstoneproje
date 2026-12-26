"""results/scenarios.json -> report/SCENARIOS.md"""
import json
import os

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = json.load(open("results/scenarios.json"))
ok = sum(x["passed"] for x in D)
o = ["# Test scenarios and results", "",
     f"**{ok} of {len(D)} scenarios passed.** Each scenario is an automated test with a pass rule written in "
     "`tests/run_scenarios.py`. This page is generated from `results/scenarios.json`.", "",
     "Tested on a 2-vCPU cloud VM with Python 3.13, PyTorch 2.16 (CPU) and MPICH 5.0.3, installed from `requirements.txt`. "
     "P is the number of processes.", "", "## Overview", "", "| ID | Area | Scenario | Result |", "|---|---|---|---|"]
o += [f"| {x['id']} | {x['group']} | {x['title']} | {'Pass' if x['passed'] else '**FAIL**'} |" for x in D]
for g in dict.fromkeys(x["group"] for x in D):
    o += ["", f"## {g}"]
    for x in (y for y in D if y["group"] == g):
        o += ["", f"### {x['id']}. {x['title']}", "", f"- **Why it matters:** {x['why']}", f"- **Pass rule:** {x['rule']}.",
              f"- **Measured:** {x['result']}", f"- **Result:** {'Pass' if x['passed'] else 'FAIL'} ({x['seconds']} s)"]
o += ["", "## Problems the tests found, now fixed", "", "| Problem | Fix | Covered by |", "|---|---|---|",
      "| The all-reduce benchmark crashed when P was not a power of two | Recursive doubling is skipped for those P | S04 |",
      "| Resuming inside an epoch trained again on images already seen | The checkpoint stores the position in the epoch and the random state | S10, S12 |",
      "| The runner hid failed experiments | Failures are printed and counted, and the script exits with an error | S15 |",
      "| `--out file.jsonl` without a folder crashed when saving | The current folder is used | manual check |",
      "", "## Run the tests", "", "```bash", "bash get_data.sh", "python tests/run_scenarios.py            # all, about 25 minutes on 2 cores",
      "python tests/run_scenarios.py S01 S10    # only some", "python tests/make_doc.py                 # rebuild this page", "```", "",
      "## What these tests do not cover", "",
      "- Several machines, a real network or GPUs: everything ran on one 2-core machine.",
      "- Speed-up from adding processes: 2 cores are too few to show it.",
      "- S08 and S09 are single timing runs with wide pass limits. The measured results in the report use repeated runs.",
      "- Accuracy after one epoch shows that learning works. It is not the model's final accuracy."]
open("report/SCENARIOS.md", "w").write("\n".join(o) + "\n")
print(ok, "of", len(D))
