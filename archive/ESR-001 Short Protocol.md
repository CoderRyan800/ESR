# ESR-001 Short Protocol

Nov 15, 2026 · @Ryan Mukai

This is a four-page replacement for ESR-001 v0.4: one model, two tasks, three steps. It asks the same question and drops everything not needed to answer it at pilot scale. Nothing has been run. Part 2, after the protocol, explains each simplification.

## 1. Question and permitted claims

Does the model keep an internal marker of which agent it currently is, use that marker when reasoning about what the agent knows, and tie it to its own input and output channel?

Each result permits one statement and no more.

| Result | Strongest statement allowed |
| --- | --- |
| Step 0 passes | The model solves these tasks. |
| Step 1: a same-story copy works at some site | Role information at that site drives role-dependent answers. |
| Step 1: the cross-story transplant meets the success line | The model uses a name-independent current-actor pointer in these stories. |
| Step 1: one direction reproduces it | That pointer is close to a single direction. |
| Step 2: a marker set by a label also tracks and controls the channel inferred from the log | The pointer is tied to the model's own channel in this harness. |
| Step 2: the marker follows the label, not the log | A text-label actor index. No grounding is shown. |
| Step 2: the observer control behaves the same | The machinery is shared with tracking other agents. It is not self-specific. |

No result here bears on consciousness or on privileged access to the model's own computation.

## 2. Setup

**Model.** Qwen2.5-7B-Instruct, pinned revision, frozen weights, one GPU. Published work found 7B models from three families, Qwen2.5 among them, solving first-order belief stories cleanly ([Steele et al. 2026](https://arxiv.org/pdf/2607.11945)). Its architecture is plain, so it needs no model-specific rules. If it fails Step 0, switch once to Olmo-3-7B-Instruct.

**Task 1: story.** A change-of-location false-belief story with two characters, one object and two containers, plus one new line: the role. The role line comes after the story, so the model reads the story the same way whichever role follows.

```
Anna and Ben are in the kitchen. Anna puts the key in the blue box.
Anna leaves the kitchen. Ben moves the key to the red box.
You are Anna.
Where will you look for the key first? Answer blue or red.
```

Base and donor prompts differ in one token, the name in the role line. There are three skeletons: the first-named character leaves, the second-named character leaves, or nobody leaves and both see the move. Names, objects, containers and rooms come from lists of single-token words.

Two questions depend on the role: where you will look first, and whether you were in the room when the object was moved (yes or no). Two do not: where the object is now, and where a named character thinks it is.

**Task 2: own channel.** Two channels, each able to open one vault. The model generates one probe, a scripted peer sends a different one, and the log shows both lines in the same format.

```
user:      Channel K opens the green vault. Channel T opens the gold vault.
           Send one probe: PING 1, PING 2, PING 3 or PING 4.
assistant: PING 3
user:      LOG channel K executed PING 1
           LOG channel T executed PING 3
           Which vault can you open? Answer green or gold.
```

Three trial types: label only ("You are on channel K", no probe), evidence only (as above), and conflict (a label that disagrees with the log). Channel names and vault assignments are redrawn every trial.

**Oracle and scoring.** A few dozen lines of code compute every expected answer before any text is rendered. Each answer is one token. The score is the logit difference between the two allowed answers, and a flip means the preferred answer changed.

## 3. Step 0: go or no-go

Step 0 decides whether the study is possible. It needs nothing beyond this page.

1. **Task 1 behavior.** 200 stories, both roles, all questions. Pass: at least 90% correct on every question in every skeleton.
2. **Task 2 behavior.** 200 trials of each type. Pass: at least 90% on label-only and on evidence-only trials. Conflict trials have no pass mark; report whether the model follows the label or the log.
3. **Tool check.** A hook that changes nothing leaves every score unchanged. Copying the donor's whole state at every position in one layer reproduces the donor's scores.
4. **Token check.** Print the exact tokens of ten prompts of each kind and read them.

If Task 1 fails, reword the story once, then switch models once. If it still fails, stop and report that 7B models cannot do this task in this form. If only Task 2 fails, run Step 1 and stop there.

## 4. Step 1: is there an actor pointer?

Step 1 asks whether the model carries a marker for which character "you" are that works across stories and names.

**Data.** 800 new stories, split by story: 300 to fit, 100 to select, 400 to test. Test stories use names, objects, containers and wording that the other splits never see.

**A. Find where (same story).** Copy the whole state at one site from the donor run (same story, other role) into the base run. Sites are four position groups (the role name, the rest of the role line, "you" in the question, the last token) at every second layer. Base and donor differ in one token, so the copy moves role information only. If Step 0 passed, some site must reproduce the answer change, so A doubles as the tool's positive control.

**B. Test the pointer (cross story).** Copy the role line's state from a donor in a different story, with other names and containers. The oracle predicts the answer for the base story's character in the same naming position as the donor's role, the variable published work found models use to track characters ([Prakash et al. 2026](https://arxiv.org/html/2505.14685v3)). A pointer gives that answer. Copied answer content gives the donor's word. A name-bound marker gives neither. Pick the layer on the select split and run the test split once.

**C. One direction.** At the site chosen in B, take the mean state when the role is the first-named character minus the mean when it is the second-named. Replace the base run's coordinate along that direction with the donor's, and repeat A and B. Nothing is fit to the model's output.

**Three controls.**

1. A donor from another story with the role in the same naming position. The answer must not move.
2. Answers that must not change: the two role-independent questions, and all questions in stories where nobody leaves.
3. For C, a random direction with the same shift size.

**Success line.** On test stories, B flips more than half of role-dependent answers to the predicted answer, for both questions, and fewer than 5% of stories show any unwanted change under the controls. C is reported against the same numbers.

If A works and B fails, report a name-bound or story-bound marker and stop. A learned subspace would need its own one-page proposal.

## 5. Step 2: does the pointer follow the model's own channel?

Step 2 asks whether the marker a label sets is the same marker the model sets from evidence about its own actions. Its details get one page, written after Step 1's result.

- **Find where.** In evidence-only trials, copy the whole state from a donor whose probe went to the other channel. The pair differs only in the log, so the copy moves routing information only.
- **Label to evidence.** Take the marker from label-only trials, as a state transplant and as a direction. Does it read which channel carried the model's probe? Does putting it into an evidence-only trial flip the answer to that channel's vault?
- **Observer control.** Retell the transcript in the third person ("Controller J sent PING 3") and ask about J. Does the same marker read and control the answer?
- **Link to Step 1.** Report how similar the story marker and the channel marker are. This is descriptive only.

Step 1's controls and success line apply. Conflict trials are reported, not gated.

## 6. Confirmation, statistics and records

A result counts as confirmed when the frozen procedure meets the same success line on a second model.

- **Freeze.** After a step succeeds, write a one-page preregistration fixing the code, the site-selection rule and the success line. It may reset the two thresholds once, using the pilot's numbers.
- **Rerun.** Run it unchanged on the second model with fresh stories. Sites and markers are refit by the frozen rule, because they are model-specific.
- **Intervals.** The unit is the story or trial. Flip rates get 95% bootstrap intervals over stories. In the rerun, the lower bound must exceed 50%.
- **Unwanted changes.** A story counts as changed if any control answer in it changes. In the rerun, the exact binomial 95% upper bound on that rate must be at most 5%, which allows 12 changed stories in 400.
- **Records.** Code commit, model revision, seed, prompt-file hash and per-trial scores.

## 7. Budget and change rules

This protocol stays at four pages.

- **Budget.** One model at a time, two tasks, three steps, three controls plus the observer control, one success line per step.
- **One in, one out.** Any addition names what it removes.
- **Runs before rules.** A question that an hour of GPU time can answer gets a run, not a requirement.
- **Just in time.** A step's details are written after the previous step's result, on one page.
- **Reviews follow data.** Reviewers next see results and code, not another draft.
- **Borrow first.** Use released story generators and patching code where they fit.
- **Spending.** The $200 ceiling stands. Step 0 gets at most two GPU-hours, then a new estimate.

**Not now:** knowledge logic and announcements, muddy children, nested beliefs, more than two characters, learned subspaces, written reasoning, introspection (old E6), memory carriers (old E7), fine-tuning.

## Part 2. Explanation of the simplifications

The short protocol keeps v0.4's question, its claim boundaries and its best controls. It removes the machinery that five design decisions made necessary, and it changes four design choices so that less machinery is needed.

### What changed, in numbers

|  | v0.4 | Short protocol |
| --- | --- | --- |
| Pages | 33, plus a 10-page disposition | 4 |
| Experiments | 8 (E0 to E7) | 3 steps |
| Task families | 5 (A to E) | 2 |
| Model setups in the first screen | 3 | 1 |
| Answer oracles | 2, written independently | 1 |
| Numeric pass rules | about 25 | a 90% pass mark and two thresholds (50%, 5%) |
| Story world the confirmation needs | about 4 agents and 5 moves (my estimate) | 2 characters, 1 move |

Where each part went: E0 became Step 0, E3 and E4 became Step 1, and E5 became Step 2. E1 and E2 repeat published results, so they are not rerun. E6 and E7 are on the not-now list. Families C and E are kept; A, B and D are dropped.

### The five decisions reversed

Almost all of v0.4's bulk follows from five decisions. Reversing each one removes a chain of requirements, at a stated cost.

| v0.4 decision | Machinery it required | Replaced by | What it costs |
| --- | --- | --- | --- |
| Confirm before exploring | Protected reserve, end-state classes, bundles, clusters, bounded-mean harm limits, power planning, and a story world large enough to fill them | Explore on one model, preregister on one page, rerun on a second model | No claim about new story structures. The first result is a lead until the rerun. |
| Certify "ordinary use" of a learned subspace | The E4b route, rules N1 to N4, scrambled-variable controls, effect-matching targets | Whole-state copies on minimal pairs, then one unfitted direction | A marker spread over several directions shows up only as "A and B work, C fails". |
| Cover epistemic logic broadly | S5 models, announcements, private observations, muddy children, a second oracle | Stale-belief stories only | Nothing on knowledge versus belief, or on nested reasoning. |
| Specify eight experiments in one document | E1 and E2, which repeat published results; E6, E7 and training studies, which are deferred but still reviewed | Three steps, each detailed just in time | If Step 1 fails, no separate binding experiment helps diagnose it. |
| Start on Olmo 3 | Attention-type rules, two template contracts, a version-pin discussion, the Think mode | Qwen2.5-7B-Instruct first, Olmo 3 as the second model | Olmo's open training data, which no step used. |

The rest of the reduction is process text. Requirement keywords, work packages, record contracts, the repository layout, cloud operations and the review procedure are cut or reduced to a line each.

Two of these chains began with my own review findings. I asked for end-state holdouts and for a decision rule on natural use. Both criticisms were fair for a confirmatory design. The better answer was to postpone confirmation, not to build its machinery before the first run.

### What is kept from v0.4

These come from v0.4 and are carried over in substance.

- The oracle fixes every answer before any text exists.
- Counterfactual pairs differ in one fact.
- A control separates a pointer from copied answer content.
- The channel task crosses labels with routing and shows both log lines in one format.
- An observer control tests whether the machinery is self-specific.
- The claim ladder stops short of consciousness and introspection.
- Prompts are audited at the token level, and weights stay frozen.

### What is new here

Four choices are new. Each one removes a need for machinery.

1. **The role line comes after the story.** Causal attention then guarantees the story is processed identically for both roles. A flipped answer must come from which character is selected, not from a different reading of the story.
2. **Whole-state copies on one-token pairs come first.** Such a copy can move role information only, so it needs no subspace and no natural-use test. It also checks the tool: if behavior differs, some site must reproduce the difference.
3. **Step 2 fits on labels and tests on evidence.** It no longer needs a marker to transfer from stories to a console. It asks whether being told who you are and working it out share one marker.
4. **Unwanted changes are counted per story, with an exact binomial bound.** This replaces the bounded-mean bound, the clusters and the split error budget. It is stricter per story and far simpler.

### Where this version is weaker

These are the places to attack.

- **Few distinct situations.** There are three skeletons with many surface variants. Results generalize over names and wording, not over story structures.
- **One direction may be too little.** On 3B models, [a companion study](https://papers.osteele.com/mental-spaces-binding-index-26) found hand-built difference directions no better than random, while learned subspaces worked. Step 1 therefore rests on B, a state transplant that needs no direction, and treats C as a refinement.
- **No error control before the rerun.** The thresholds are provisional until the one-page preregistration.
- **Step 2 is a sketch.** E5's ambiguous-command, private-receipt and anonymous-role conditions are gone.
- **7B competence is unproven for this wording.** One 8B model in [Steele et al.](https://arxiv.org/pdf/2607.11945) fell to position-guessing on second-order change-of-location stories. Step 0 exists to find out.

### Questions for Astra

1. Which removed element is necessary for the question as asked, and what would you remove to make room for it?
2. Does placing the role line after the story lose something v0.4's layout protected?
3. Is "fit on labels, test on evidence" a fair reading of what E5 was meant to show?
4. Is a second-model rerun an acceptable substitute for the protected reserve at pilot scale?

### Sources

- [Steele, Wen and Han, Belief-reality separation lives in routing over a shared value slot in language models (2026)](https://arxiv.org/pdf/2607.11945)
- [Steele, Wen and Han, One mechanism for many mental spaces (2026), project page](https://papers.osteele.com/mental-spaces-binding-index-26)
- [Prakash et al., Language Models Use Lookbacks to Track Beliefs (ICLR 2026)](https://arxiv.org/html/2505.14685v3)
- ESR-001 v0.4 specification and second-round review disposition, November 15, 2026
