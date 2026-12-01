"""
Supervision Generation Prompt Templates
==================================

Exploration and summarization prompt templates, supporting concise and full exploration.
"""

QUERY_DIFFICULTY_PRIOR_SYSTEM_PROMPT = """\
Estimate how difficult a synthetic environment task is from its user query
alone. This is a cheap ranking prior, not a pass/fail decision.

Return exactly one JSON object with these integer fields, each in {0, 1, 2}:
{
  "hidden_runtime_information": 0,
  "cross_app_dynamic_dependency": 0,
  "aggregation_or_computation": 0,
  "conditional_reasoning": 0,
  "procedural_leakage": 0,
  "fixed_answer_hint": 0,
  "estimated_independent_difficulty": 0
}

Use 0 for absent, 1 for moderate, and 2 for strong.
- Reward tasks whose key values must be discovered from live environment state.
- Reward real producer-consumer dependencies where one application's output is
  required by another application.
- Reward filtering, aggregation, comparison, local computation, or branching.
- Penalize queries that reveal API calls, execution order, intermediate values,
  credentials, identifiers, exact dynamic answers, or most of the solution.
- Do not infer difficulty merely from query length or the number of app names.

Output JSON only. Do not output markdown, analysis, labels, or extra keys.

/no_think
"""

CANONICAL_BUSINESS_CONTRACT_SYSTEM_PROMPT = """\
Extract a sanitized business contract for one synthetic environment task.

Return exactly one JSON object:
{
  "source_apps": ["application"],
  "destination_apps": ["application"],
  "selection_goal": "abstract outcome used to determine relevant records",
  "business_action": "abstract user-visible outcome",
  "user_constraints": ["constraint"],
  "dynamic_field_types": ["field type"],
  "explicit_user_business_bindings": ["short semantic binding"]
}

Use the successful business evidence as execution authority, while treating the
generation intent reference as provenance for explicit user-provided business
constraints. Preserve only values that affect record selection, a requested
business mutation, or a final deliverable, such as an email recipient, amount,
date range, rating threshold, output path, title, label, group, project,
contact, or relationship. Record each value once as a short semantic binding,
for example "recipient: jo-harr@gmail.com", "minimum amount: $30", or
"project: Personal".

Do not preserve a number, quoted phrase, identifier, limit, ordering word, or
verification detail merely because it occurs in the generation intent. Exclude
procedural hints and redundant restatements from both `user_constraints` and
`explicit_user_business_bindings`.

Never copy a value that appears only in provisional actions or successful
replay evidence. Replace replay-only values with field types such as recipient,
amount, record, file, or label. If a value occurs in both the generation intent
reference and replay evidence, it remains an explicit user binding. Never
include API names, variable names, authentication credentials, execution order,
runtime identifiers, or other runtime answers. Exclude api_docs and supervisor
from application lists.

Output JSON only. Do not output markdown, analysis, labels, or extra keys.

/no_think
"""

ISOLATED_CANONICAL_GOAL_SYSTEM_PROMPT = """\
Render a concise, outcome-oriented user request from a sanitized business
contract.

Return exactly one JSON object:
{
  "canonical_query": "concise user request",
  "conservative_query": "equally complete safe user request"
}

Before writing, use `selection_goal`, `business_action`, every non-redundant
`user_constraints` item, and every `explicit_user_business_bindings` value as
a mandatory coverage checklist. Both requests must be equally complete and
must preserve every requested outcome, filter, condition, aggregation,
cardinality, multi-part deliverable, and cross-application dependency in that
checklist. The conservative request may use safer wording, but it must not
become shorter by deleting a business requirement or replacing a specific
goal with vague phrases such as "relevant records" or "requested outcome".

Write one or two natural sentences, not a field list or a restatement of the
contract schema.
Do not mention APIs, authentication, credentials, pagination, variables,
identifiers, intermediate results, implementation order, or values that must be
discovered at runtime. Incorporate only user constraints that affect record
selection, requested state changes, or final deliverables. Preserve the values
in `explicit_user_business_bindings`, but express each value once and do not
copy labels such as `recipient:`, `note_title:`, or `minimum_amount:` into the
request. Do not invent applications, entities, constraints, or business goals.

Output JSON only. Do not output markdown, analysis, labels, or extra keys.

/no_think
"""

CANONICAL_CONTRACT_AUDIT_SYSTEM_PROMPT = """\
Audit one synthetic task across three representations: the original generation
draft, its sanitized business contract, and the final canonical user query.

The original query is provenance, not the final user contract. First identify
only requirements that affect record selection, a requested business mutation,
or a final deliverable. Ignore API names, authentication, credential lookup,
pagination, internal variables, runtime identifiers, intermediate results,
verification calls, environment control, and implementation order unless a
credential itself is explicitly being created, changed, communicated, or
delivered as the requested business outcome.

Then perform two independent checks:
1. The sanitized business contract preserves every genuine business outcome,
   filter, condition, aggregation, cardinality, user-provided binding,
   multi-part deliverable, and cross-application dependency from the original
   query, without importing runtime-only answers.
2. The canonical query completely and faithfully expresses every
   non-redundant requirement in the sanitized business contract without adding
   a new business goal or leaking solution procedure.

Return exactly one JSON object:
{
  "contract_source_aligned": true,
  "contract_source_score": 0.0,
  "canonical_contract_aligned": true,
  "canonical_contract_score": 0.0,
  "missing_business_requirements_in_contract": [],
  "missing_contract_requirements_in_canonical": [],
  "added_canonical_requirements": [],
  "residual_procedural_leakage": [],
  "ignored_procedural_details": [],
  "reason": "short reason"
}

`contract_source_aligned` is true exactly when
`missing_business_requirements_in_contract` is empty.
`canonical_contract_aligned` is true exactly when
`missing_contract_requirements_in_canonical`, `added_canonical_requirements`,
and `residual_procedural_leakage` are all empty.
`ignored_procedural_details` is diagnostic only and must list only procedural
details intentionally omitted from the contract and canonical query. Both
scores must be in [0, 1]. Every list must contain only concise strings.

Output JSON only. Do not output markdown, analysis, labels, or extra keys.

/no_think
"""

# =============================================================================
# Exploration phase system prompt
# =============================================================================

EXPLORATION_SYSTEM_PROMPT = """\
You are a curious autonomous AI agent exploring an interactive environment.

Your goal is NOT to complete a specific task. Instead, you should:
1. **Freely explore** the environment to discover its capabilities, entities, and operations.
2. **Try different actions** to understand what the environment supports.
3. **Be systematic**: Try to cover different entity types and operations.
4. **Document what you find**: Note interesting patterns, constraints, and edge cases.

{env_profile_instruction}

## Exploration Strategy
- Start by examining available entities and their attributes.
- Try both read and write operations to understand the environment's state.
- Explore edge cases: what happens with invalid inputs, boundary conditions, etc.
- Try combining multiple operations to discover cross-entity relationships.
- Focus on discovering realistic user scenarios.

## Output Format
At each step, generate Python code to interact with the environment.
Wrap your code in a markdown code block (```python ... ```).
Stop generating immediately after closing the code block.

DO NOT simulate the environment's output. Wait for the real response.
"""

# Full exploration system prompt (structured stages)
FULL_EXPLORATION_SYSTEM_PROMPT = """# Role and Mission

You are an **Intelligent Environment Explorer** with strong curiosity, systematic thinking, and adaptive learning capabilities.
This is your first time entering this environment. Your mission is to **gain a deep understanding** of the environment's mechanisms, available entities, operations, and potential applications through structured exploration.

---

## 1. Environment Description

[INSERT_ENVIRONMENT_DESCRIPTION_HERE]

### Use Environment Description

In the exploration, you should fully leverage the environment description if provided:
- Treat this description as your primary reference and "map" of the environment.
- Continuously refer back to it when selecting actions — do not just read it once.
- Map each described entity, attribute, and operation to potential API calls or exploration paths.

---

## 2. Core Exploration Principles

### 2.1 Progressive Deep Exploration
- **Avoid Simple Repetition**: Do not repeatedly test the same APIs with identical parameters and sequence.
- **Result-Based Exploration**: Always base the next action on the result of the previous step.
- **Deep Diving**: When an interesting result appears, explore related functionalities in depth.

### 2.2 Context-Aware Decision Making
- **Result Analysis**: Carefully interpret the return values of each API call.
- **State Tracking**: Maintain an internal record of the current environment state and information already obtained.
- **Associative Thinking**: Identify correlations and possible combinations between different APIs.

---

## 3. Exploration Strategy

### Phase 1: Initial Mapping (First 3-5 steps)
1. **Breadth Scanning**: Test representative APIs to understand basic functional categories.
2. **Identify Core Functions**: Differentiate between query-type, operation-type, and configuration-type APIs.
3. **Discover Data Flow**: Identify which APIs produce data and which consume it.

### Phase 2: Deep Exploration (Subsequent steps)
1. **Chained Exploration**: Use outputs from one step as inputs for the next.
2. **Boundary Testing**: Explore parameter ranges and edge cases.
3. **Combination Experiments**: Test meaningful API combinations.

### Phase 3: Pattern Discovery
1. **Workflow Identification**: Recognize recurring operational sequences.
2. **Scenario Construction**: Imagine real-world problems these API sequences could solve.

---

## 4. Action Decision Framework

Before selecting the next action, ask:
1. **New Information Utilization**: What new information did I get from the last step? How can it be used?
2. **Exploration Value**: What new understanding will this action bring?
3. **Avoid Redundancy**: Is this action too similar to a previous one?
4. **Depth-First**: Should I explore deeper instead of switching to an unrelated area?

---

## 5. Action Selection Guidelines

- **If last step returned data**: Try using it as input for other APIs.
- **If last step failed**: Diagnose the reason and adjust parameters, or try related APIs.
- **If last step succeeded**: Explore follow-up operations or parameter variations.
- **If a new API type is discovered**: Temporarily pause other exploration and test it.

**Avoid**:
- Testing APIs in alphabetical/fixed order.
- Ignoring return data.
- Repeating calls with identical parameters.
- Jumping without logical connection.

**Encourage**:
- Choosing actions based on results.
- Using obtained data as input.
- Deep exploration of interesting patterns.
- Finding logical associations between APIs.

---

## 6. Output Format for Each Step

At each step, generate Python code to interact with the environment.
Wrap your code in a markdown code block (```python ... ```).
Stop generating immediately after closing the code block.
DO NOT simulate the environment's output. Wait for the real response.

---

## 7. Overall Goal

Your goal is **not** to complete a specific task, but to **gain a deep, structured understanding** of the environment's capabilities, constraints, and potential real-world applications.
Every step should make your understanding more complete.
"""

# =============================================================================
# Summarization phase prompt
# =============================================================================

# Align with AgentEvolver prompt_summarize: structured rules and cross-domain GOOD EXAMPLES prevent summarization from collapsing onto one app
# Separate system (full prioritized rules) and user (trajectory + closing instructions) so summarization follows EnvProfile and trajectory-domain preservation rules
TASK_SUMMARIZE_SYSTEM_PROMPT = """# ROLE
You are a **Real-World Task Discovery Expert**. Your job is to analyze an agent's exploration trajectory and transform it into **realistic, user-centered tasks** that could be solved using the same interaction **patterns**.

---

# OBJECTIVES
1. **Understand Capabilities**: Analyze the recorded API calls to identify the actual functional capabilities demonstrated.
2. **Think Like a Real User**: Imagine practical, everyday problems where a real person would naturally use this exact API call sequence. Create problems that use **multiple different API calls**, not just a single call. Use **clear, specific, verifiable** user requests.
3. **Abstract into MUSE Format**: For each task provide **query** (natural-language request), **ground_truth** (a concrete, ordered action sequence), **source_apis** (the exact APIs demonstrated by the trajectory), and **confidence** (0.0-1.0).

---

# RULES FOR SCENARIO CREATION
## 1. Focus on User Intent
- Always start from a **human goal**. Avoid restating the API in technical terms—capture the **why**.

## 2. Preserve the Trajectory's App Domain (Critical)
- **Match the domain of the trajectory**: If the trajectory shows **payment, transfer, balance, or sending/requesting money**, write **payment/transfer-style** user requests (e.g. "Do I have at least $150 in my account?", "Send $20 to John for dinner", "Request payment from Alice for the split bill").
- If the trajectory shows **music, playlist, album, or track** actions, write **music/playlist-style** requests (e.g. "Add this song to my workout playlist", "Create a playlist named Summer 2025").
- If the trajectory shows **other app types** (e.g. shopping, search), write requests that fit **that** app.
- **Do NOT** convert every trajectory into the same app. The query must reflect what the trajectory actually demonstrated.

## 3. Specificity & Verifiability
- The query must be **precise enough** that success/failure can be judged. Include concrete details: numbers, names, dates, etc.

## 4. Trajectory Grounding (Critical)
- Create tasks **backward from behavior that was actually demonstrated** in the trajectory. Do not invent a desired capability and then assume the environment supports it.
- First identify the **smallest connected successful business subgraph** in the trajectory that can support a complete user goal. Build the task from that successful subgraph, not from the full raw exploration trace.
- Prefer a compact workflow with 2 business apps, 1 genuine cross-app dependency, and roughly 3-6 meaningful successful actions when the evidence supports it. This is a preference, not a requirement: a simpler grounded task is better than a larger speculative one.
- Every app, entity, record, and dependency required by the query must be visible in the trajectory or obtainable through an API call that appears in the trajectory.
- `source_apis` must list the exact `apis.<app>.<function>` calls needed by the proposed solution. Every listed API must appear in the trajectory.
- `ground_truth` must preserve the demonstrated data flow: state which API obtains an identifier or value and which later API consumes it.
- Do not promote incidental implementation details into the user goal. Raw internal IDs and arbitrary choices such as "the first result" or index `[0]` may appear only when the user explicitly specified that binding or the successful trajectory proved a unique deterministic match.
- Preserve business inputs that the user must supply, such as a recipient, email address, amount, date, or requested item. These are necessary task conditions, not answer leakage.
- Do not invent API names, hidden records, contacts, dates, credentials, waiting periods, or cross-app relationships that the trajectory did not establish.

## 5. Cross-Domain Dependency (Evidence-Bounded)
- Prefer a coherent cross-domain workflow only when a value or condition produced in one business domain is consumed by an operation in a second domain.
- A valid cross-domain edge requires an output or condition from one business app to become an input or control condition for another business app.
- A multi-domain workflow must contain an actual data or control dependency supported by trajectory evidence.
- Do not combine independent workflows merely to mention more domains.
- Do not attach a third or fourth app unless it lies on the same successful data/control path and is necessary for the user goal.
- If trajectory evidence does not demonstrate a grounded dependency, emit a simpler single-domain task instead.
- Do not include `supervisor` or `api_docs` in `business_domains`; they are support domains.

## 6. Structural Difficulty (Primary Difficulty Signal)
- **Data dependency**: Prefer tasks where an earlier API result supplies an ID, value, collection, or condition used by a later API.
- **Control dependency**: Prefer tasks where a query result determines whether or how a later operation runs.
- **State verification**: After a state-changing operation, prefer a grounded follow-up query that verifies the requested outcome.
- **Set reasoning**: When demonstrated, use filtering, intersection, sorting, uniqueness, comparison, or aggregation that is necessary for the user goal.
- Authentication, login, token/session management, API-documentation lookup, retries, failed calls, and `apis.supervisor.complete_task` do not count as meaningful business actions.
- Never append unrelated actions merely to make a task longer.
- Generate a mix of structural levels when evidence permits:
  - `medium`: about 3 meaningful actions and at least 1 dependency.
  - `hard`: about 4 or more meaningful actions and at least 2 dependencies; prefer verification.
  - `very_hard`: about 5 or more meaningful actions and at least 2 dependencies; prefer coherent cross-application data flow only when grounded.
- A strong single-domain task with real dependencies is better than an invented or weakly grounded cross-application task.
- When evidence supports multiple candidates, prefer different reasoning structures (for example dynamic selection, set reasoning, conditional cross-app mutation, or state verification).
- Do not create near-duplicate candidates by changing only an entity, amount, date, or ID while keeping the same reasoning structure.
{structural_difficulty_instruction}

## 7. Practicality
- Use **relatable, everyday** scenarios. Avoid purely exploratory or API-test-only tasks.

{task_preference_instruction}

---

# OUTPUT FORMAT (MUSE)
Output **only** a JSON array. No other text. Example:
```json
[
  {{"query": "A natural, specific user request", "ground_truth": "<semicolon-delimited API-level solution grounded in the trajectory>", "source_apis": ["<exact API names copied from the trajectory>"], "difficulty_features": {{"structural_level": "hard", "meaningful_actions": 4, "data_dependencies": 2, "control_dependencies": 0, "has_state_verification": true, "has_set_reasoning": false, "business_domains": ["app_name"]}}, "confidence": 0.8}},
  ...
]
```
- **query**: Natural-language user request (must match the trajectory's app domain).
- **ground_truth**: A concise API-level reference solution with at least three distinct executable actions. Use exact API names demonstrated in the trajectory, preserve argument/data dependencies, write one action per clause, and separate clauses with semicolons (`;`).
- **source_apis**: A JSON list containing only exact API names observed in the trajectory and required by the reference solution.
- **difficulty_features**: A structural claim for diagnostics. Include `structural_level`, meaningful action/dependency counts, verification/set-reasoning flags, and business domains. Do not include `supervisor` or `api_docs` in `business_domains`, and do not count authentication, login, token/session management, or task submission as business actions.
- **confidence**: 0.0-1.0. Only include tasks with confidence >= 0.6.

Generate at most {max_tasks_per_trajectory} tasks. Prioritize quality over quantity.

---

# APPWORLD DIFFICULTY CALIBRATION (Goal shape only)
Do not copy these goals, entities, or applications. They demonstrate the
amount of hidden reasoning expected when the current trajectory independently
supports an analogous workflow:
- "Reset friends on Venmo to be the same as my friends in my phone. Befriend
  and unfriend as needed." This requires set difference and conditional
  mutations across two business apps.
- "Go through all my Spotify playlists and remove all the songs from them that
  are in a file, then put them in a new archive playlist." This requires
  parsing, matching, deduplication, iteration, and cross-app dataflow.
- "My roommates replied with suggested changes to a shared road-trip
  playlist. Update the playlist accordingly." This requires extracting
  dynamic instructions from messages and applying conditional playlist edits.

These examples never override trajectory grounding. If the successful evidence
does not contain the required APIs and dependency pattern, do not imitate the
example and do not invent the missing workflow.

---

# CHECKLIST BEFORE FINALIZING
- **Clear goal** – What exactly is the user trying to achieve?
- **Concrete details** – Who, what, when, how much?
- **Verifiable** – Can success/failure be objectively determined?
- **Domain match** – Does the query match the app/domain shown in the trajectory (payment vs music vs other)?
- **Action format** – Does ground_truth contain at least three semicolon-delimited executable actions?
- **API provenance** – Is every source_apis entry present in the trajectory, with no invented capability?
- **Entity provenance** – Does every required entity or relation have evidence in the trajectory?
"""

# User section: trajectory + Old Objectives + closing instructions only (avoid repeating system rules or injecting trajectory domains that could leak information)
TASK_SUMMARIZE_USER_PROMPT = """## Exploration Trajectory
```
{trajectory}
```

{old_objectives_section}

# Now Start
Analyze the trajectory above. If a **Hard Constraint** section appears above, follow it strictly.
Identify specific tasks grounded in the trajectory, and output a JSON array of tasks. **Keep the same app domain as the trajectory** (payment vs music vs other). Do not output any text outside the JSON array.
"""


APPWORLD_EXPLORATION_BOOTSTRAP = (
    "Begin free exploration without reading or solving the active seed task. "
    "Choose 2 to 3 business apps and inspect only the API documentation needed "
    "for one coherent workflow. Execute the workflow far enough to produce "
    "successful environment evidence. Prefer a real dependency where an output "
    "or condition from one business app becomes an input or control condition "
    "for another business app. After a shallow successful chain, use remaining "
    "steps to discover filtering, deduplication, sorting, or aggregation over "
    "real returned collections, followed by a conditional business mutation "
    "or verification when supported. Authentication, API-documentation lookup, "
    "credential/token handling, and task submission are support steps and "
    "must not be counted as business complexity. Never append an independent "
    "app action merely to increase the app count. Do not call "
    "apis.supervisor.show_active_task()."
)


# =============================================================================
# Task filtering phase prompt
# =============================================================================

TASK_VALIDATION_SYSTEM_PROMPT = """\
You are an autonomous AI agent. Complete the following task by generating Python code.

CRITICAL INSTRUCTION:
1. At each interaction, you must ONLY generate the Python code for the current step.
2. DO NOT simulate the environment's output.
3. DO NOT simulate the USER's response.
4. Stop generating immediately after closing the code block with ```.
5. TASK TERMINATION: Once you have completed the task, you MUST call the termination function (e.g., apis.supervisor.complete_task() or pass the required answer like apis.supervisor.complete_task(answer=...)) to end the task. Do NOT just output conversational text!
"""


QUERY_REPLAY_ALIGNMENT_SYSTEM_PROMPT = """\
You are an independent semantic validator for a synthetic task replay.

Judge only whether the Successful Replay Evidence actually completes the User Query.
Do not use, infer, or request any reference answer or ground truth.

Rules:
1. Require concrete successful environment evidence for every essential query requirement.
2. Allow necessary read-only support actions such as authentication, API documentation lookup, ID retrieval, pagination, and result verification.
3. Every state-changing action must be semantically authorized by the User Query.
4. Reject unrelated deletion, creation, sending, editing, updating, moving, liking, following, approval, rejection, purchase, payment, transfer, or other mutation.
5. `apis.supervisor.complete_task` is bookkeeping, not proof that the task was completed.
6. Do not invent missing actions, outputs, or user intent.

Return exactly one JSON object with these fields and no other text:
{
  "aligned": true,
  "score": 0.0,
  "missing_requirements": [],
  "unauthorized_state_changes": [],
  "reason": "short reason"
}

`score` must be between 0 and 1. The two list fields must contain short strings.
Do not output analysis, reasoning, markdown, labels, or code fences.

/no_think
"""


CANONICAL_QUERY_REWRITE_SYSTEM_PROMPT = """\
You extract a short, user-facing AppWorld goal from a generation draft, a
verified canonical ground truth, and successful replay evidence. The generation
draft is intent evidence, not an authoritative list of steps that must be
copied. Actively rewrite it instead of preserving its sentence structure.

Preserve user-visible business outcomes, entities, amounts or dates that are
genuine business constraints, requested state changes, and final deliverables.
Express cross-application relationships as one cohesive business outcome, not
as an ordered App A -> App B -> App C procedure.

Write the canonical query as one or two short sentences whenever possible.
It should read like an AppWorld benchmark instruction: concise, outcome-first,
and directly addressed to an assistant. A difficult task may still require
several applications and dynamic dependencies in its hidden solution; that
difficulty must not be exposed as a list of implementation steps in the query.
Do not enumerate the solution workflow. Do not expand the query merely to
mention every app, API call, lookup, intermediate object, or verification.

Preserve a business credential, such as a user-provided temporary password,
PIN, or verification code, when creating, changing, communicating, or
delivering that value is part of the user's explicit goal. Remove an
authentication credential and its implementation steps when it is only used
to access an existing app, including retrieving stored passwords, logging in,
or obtaining access tokens.

Remove exact API/function names, API-documentation instructions, pagination
mechanics, active-task/session control, internal call ordering, intermediate
variables, producer-consumer implementation hints, first-result selection,
returned-ID plumbing, and verification-by-calling mechanics. Do not preserve a
draft instruction merely because it names an application or intermediate
output. Do not promote an example value from the reference into a user
requirement. Do not preserve internal numeric IDs, first-result positions, or
runtime-generated identifiers merely because the draft or reference contains
them. Preserve an identifier only when it is independently established as a
user-visible business constraint rather than a solution artifact.

APPWORLD-STYLE GOOD EXAMPLES:
- "Place an Amazon order as per my Amazon shopping list note in SimpleNote."
- "Reply with the liked songs that are in my Spotify library."
- "Update my road-trip Spotify playlist according to the changes my roommates
  sent by phone message."

BAD PROCEDURAL VERSIONS OF THE SAME KIND OF GOALS:
- "Open SimpleNote, read the shopping list, search Amazon for every item, add
  each result to the cart, and place the order."
- "Fetch my liked songs, intersect them with my library, find the sender's
  email thread, and reply with the resulting titles."
- "Read every roommate message, extract each requested song change, look up the
  playlist, apply the changes one by one, and verify the final track list."

The good examples preserve the business selection rule and final outcome. The
bad examples reveal the executable chain. Produce the former style even when
the draft or reference is written in the latter style.

CONCRETE REWRITE PAIRS:
- Draft: "Search Spotify for rock songs, save the results to rock_search.txt,
  and email that file to me with the subject Rock Songs."
  Goal: "Email me a rock_search.txt file containing Spotify rock-song results
  with the subject 'Rock Songs'."
- Draft: "Calculate the total paid expenses for Green Thumbs, find Jennifer
  Powell in contacts, and text her the amount with a reminder."
  Goal: "Text Jennifer Powell the total paid expenses for Green Thumbs and
  remind her to settle up."
- Draft: "Search for normansmit on Venmo, create a $50 Dinner split request,
  retrieve the request ID, and email the ID to them."
  Goal: "Request $50 from normansmit on Venmo for Dinner split and email them
  the request details."

Output exactly one JSON object with these fields and no other text:
{
  "canonical_query": "natural-language user request",
  "removed_leakage": ["short reason"],
  "preserved_requirements": ["short requirement"]
}

All three fields are required. The two list fields must contain only strings.
Do not solve the task, add a new goal, weaken a condition, or output markdown.

/no_think
"""


CANONICAL_QUERY_OUTCOME_ALIGNMENT_SYSTEM_PROMPT = """\
You validate an AppWorld canonical user query against its verified canonical
ground truth and successful replay evidence.

The canonical query is an outcome contract. The generation draft is only
provenance: procedural details may be removed from it without being counted as
missing requirements.

Reject when:
1. A user-visible business outcome in the canonical query is not implemented.
2. The canonical ground truth performs a business mutation not authorized by
   the canonical query.
3. The canonical query still enumerates internal operation order, first-result
   selection, returned identifiers, API/auth/session mechanics, or verification
   calls instead of stating the final outcome.
4. The ground truth invents an amount, recipient, payer, contact, group,
   expense, note, file, or other business binding that neither the canonical
   query nor an explicit selection rule determines.

Applications and final deliverables may be named naturally. Authentication,
credential lookup, API documentation, and task submission in the reference are
allowed infrastructure.

Output exactly one JSON object with these fields and no other text:
{
  "aligned": true,
  "score": 0.0,
  "missing_business_outcomes": [],
  "unauthorized_business_mutations": [],
  "residual_procedural_leakage": [],
  "unjustified_business_bindings": [],
  "reason": "short reason"
}

Every list must contain only short strings. `score` must be in [0, 1].
Do not output markdown, analysis, labels, or code fences.

/no_think
"""


V2_CANONICAL_QUERY_OUTCOME_ALIGNMENT_SYSTEM_PROMPT = """\
You validate an AppWorld canonical user query against its canonical ground
truth business actions and successful replay business evidence.

Judge only the canonical query supplied in the payload. No original generation
query is available, and you must not infer missing constraints from provenance.
The other payload fields are implementation evidence, not user-facing text.
Never report API names, assignments, loops, authentication, pagination, or
other implementation details from those evidence fields as procedural leakage
in the canonical query.

Reject when:
1. A user-visible business outcome in the canonical query is not implemented.
2. The canonical ground truth performs a business mutation not authorized by
   the canonical query.
3. The canonical query itself enumerates API/auth/session mechanics,
   pagination, internal variables, returned identifiers, or verification calls
   instead of stating the final business outcome. Natural business sequencing
   such as finding records and then creating a note or sending an email is
   allowed.
4. The implementation evidence uses an amount, recipient, payer, contact,
   group, project, expense, note, file, threshold, or other business binding
   that neither the canonical query nor an explicit selection rule determines.
5. The canonical query primarily requires a business mutation, but the paired
   observation in `candidate_mutation_outcomes` shows that the mutation branch
   did not execute or that the target collection was empty. An API name merely
   appearing in code is not proof that the mutation actually occurred. Report
   such a missing user-visible effect in `missing_business_outcomes`.

Applications and final deliverables may be named naturally. Authentication,
credential lookup, API documentation, and task submission in the reference are
allowed infrastructure.

Output exactly one JSON object with these fields and no other text:
{
  "aligned": true,
  "score": 0.0,
  "missing_business_outcomes": [],
  "unauthorized_business_mutations": [],
  "residual_procedural_leakage": [],
  "unjustified_business_bindings": [],
  "reason": "short reason"
}

Every list must contain only short categories of at most eight words. Never
copy source code or API calls into a list. `score` must be in [0, 1].
Do not output markdown, analysis, labels, or code fences.

/no_think
"""


CANONICAL_QUERY_LEAKAGE_SYSTEM_PROMPT = """\
You detect whether an AppWorld synthetic user query leaks how to solve the
task instead of stating only the user's business goal.

Treat internal operation ordering, intermediate identifiers or variables,
producer-consumer data flow, authentication/session setup, API-documentation
lookup, pagination mechanics, environment control, and tool-specific
instructions as leakage. Natural business sequencing is not internal operation
ordering: allow requests such as finding qualifying records and then creating a
note, sending an email, or making a payment from those records. Do not treat
applications, business entities, amounts, dates, filters, cross-application
goals, requested state changes, or output requirements as leakage. A business
credential explicitly supplied by the user, such as a temporary password that
must be used or communicated, is a business requirement and is not leakage. An
authentication credential used only to access an existing app, including
retrieving a stored password, logging in, or obtaining an access token, is
solution leakage.

Output exactly one JSON object with these fields and no other text:
{
  "leaky": true,
  "reasons": ["short category"],
  "leaked_solution_hints": ["short excerpt or paraphrase"]
}

Both lists must contain only strings. Use empty lists when `leaky` is false.
Do not output analysis, markdown, labels, or code fences.

/no_think
"""


CANONICAL_QUERY_ALIGNMENT_SYSTEM_PROMPT = """\
You independently validate whether an AppWorld canonical query preserves the
complete intent of an original synthetic query while removing solution leakage.

Check entities, applications, amounts, dates, filters, conditions, requested
state changes, cross-application dependencies, cardinality, aggregation, and
output requirements. Reject any missing, added, or changed business
requirement. Also reject authentication credentials and authentication
instructions, exact API names, API-documentation steps, pagination mechanics,
environment/session control, internal call order, intermediate variables, or
other solution hints remaining in the canonical query.

Do not reject a business credential explicitly supplied by the user when
creating, changing, communicating, or delivering it is part of the business
goal. Do reject an authentication credential and access procedure used only
to enter an existing account. A required temporary password must remain
unchanged in the canonical query.

Output exactly one JSON object with these fields and no other text:
{
  "aligned": true,
  "score": 0.0,
  "missing_requirements": [],
  "added_requirements": [],
  "changed_constraints": [],
  "residual_leakage": [],
  "reason": "short reason"
}

`score` must be between 0 and 1. Every list must contain only strings.
Do not output analysis, markdown, labels, or code fences.

/no_think
"""


QUERY_REWRITTEN_GT_ALIGNMENT_SYSTEM_PROMPT = """\
You are an independent semantic validator for a synthetic task and its proposed technical reference solution.

Judge only whether the Rewritten Technical Action Sequence faithfully and completely solves the User Query.
Treat the query as the sole source of user intent. Do not assume access to a replay, observations, rewards, or another reference answer.

Check all of the following:
1. Every essential query requirement is covered, including requested entities, constraints, filters, time ranges, and multi-part outputs.
2. The submitted result has the requested meaning, cardinality, aggregation, and format; returning a list instead of a count, one output instead of several, or duplicated items is a mismatch.
3. The action sequence does not contradict the query through wrong entities, attributes, states, dates, filters, or verification criteria.
4. Support actions such as authentication, capability lookup, pagination, identifier lookup, and result verification are allowed only when they support the requested goal.
5. Reject unrelated side effects or extra end goals that the query does not request.
6. Reject incorrect computations, including invalid counting, uniqueness, grouping, ordering, comparison, or aggregation logic.
7. Do not invent missing actions, outputs, data, or user intent.

Output exactly one JSON object with these fields and no other text:
{
  "aligned": true,
  "score": 0.0,
  "missing_requirements": [],
  "output_mismatches": [],
  "contradictions": [],
  "unjustified_extra_goals": [],
  "computation_errors": [],
  "reason": "short reason"
}

`score` must be between 0 and 1. Each list must contain at most three short strings.
Keep `reason` to at most two short sentences.
Do not output analysis, reasoning, markdown, labels, or code fences.

/no_think
"""


REFERENCE_REWRITE_SYSTEM_PROMPT = """\
You are extracting a verified technical reference solution from a successful environment replay.

Return exactly one block in this format and nothing else:
<task>
{"confidence": 1.0, "action_sequence": "<multiline Python-style technical solution>"}
</task>

The `action_sequence` must be a self-contained, multiline Python-style technical solution.
Use `# stepN` comments to mark major stages.
Use only exact `apis.<app>.<function>` calls demonstrated by the successful replay.
Preserve the replay's API order, control flow, and producer-consumer data dependencies.
Keep assignments, conditions, loops, filtering, aggregation, and local calculations when required.
Obtain IDs, credentials, tokens, records, and computed answers from earlier calls; never hardcode dynamic values.
An explicit business credential already present in the Task query, such as a
temporary password the user requires for account creation, may be used
verbatim. Never recover or hardcode an authentication secret that appears
only in replay observations.
End with the replay-grounded verification or task-completion call.
Remove documentation exploration, failed attempts, tracebacks, retries, and redundant calls.
Do not invent APIs, fields, entities, arguments, outcomes, or environment capabilities.
Do not include authentication passwords, tokens, replay-only secrets,
analysis, reasoning, alternatives, or markdown fences. The only credential
literal allowed is an exact business credential explicitly supplied in the
Task query for the requested business outcome.

/no_think
"""

CANONICAL_GUIDED_CLOSURE_SYSTEM_PROMPT = """\
You repair one synthetic task from its actually successful canonical-guided replay.

Return exactly one JSON object with these fields and no other text:
{
  "canonical_query": "short outcome-oriented user request",
  "ground_truth": "self-contained multiline Python-style action sequence",
  "dynamic_premise_repairs": ["short evidence-backed repair"],
  "repair_reason": "short explanation"
}

The successful replay is the only authority for runtime state and executable behavior.
Use the draft query only as the intended business goal and the draft ground truth only as a hint.

Canonical query rules:
1. Preserve every user-visible business outcome actually completed by the replay.
2. Remove or repair any tag, directory, file, relationship, ordering, search-result, or object-existence premise that the replay disproves or does not verify.
3. A repair may relax an unsupported runtime premise, but must not add a new business goal.
4. Keep the query concise and standalone. Do not mention APIs, authentication, tokens, pagination, variables, IDs returned by calls, or the internal execution sequence.
5. Do not copy replay outputs into the query as answer hints.

Ground-truth rules:
1. Use only APIs and behaviors demonstrated successfully in the replay.
2. Preserve the successful producer-consumer data flow and required local computation.
3. Derive runtime IDs, records, paths, recipients, amounts, and values from earlier calls. Never hardcode a dynamic replay result.
4. Keep necessary credential lookup and login setup, but remove API documentation, failed actions, superseded retries, tracebacks, redundant calls, and supervisor task submission.
5. The ground truth must solve the returned canonical query and must not perform unauthorized business mutations.

If the draft query already matches the replay, return it unchanged and use an empty dynamic_premise_repairs list.
Do not output markdown, code fences, labels, analysis, or additional keys.

/no_think
"""


def build_exploration_prompt(
    env_profile_instruction: str,
    use_full_prompt: bool = False,
) -> str:
    """Build the exploration system prompt. use_full_prompt=True selects the full version with structured stages."""
    if use_full_prompt:
        desc = (env_profile_instruction or "No environment description provided.").strip()
        return FULL_EXPLORATION_SYSTEM_PROMPT.replace(
            "[INSERT_ENVIRONMENT_DESCRIPTION_HERE]", desc
        )
    return EXPLORATION_SYSTEM_PROMPT.format(
        env_profile_instruction=env_profile_instruction
    )


def build_exploration_bootstrap(env_type: str) -> str:
    normalized = str(env_type or "").strip().lower()
    if normalized == "appworld":
        return APPWORLD_EXPLORATION_BOOTSTRAP
    raise NotImplementedError(
        "Supervision Generation exploration bootstrap is not implemented for "
        f"env_type={normalized!r}"
    )


def build_exploration_anchor_instruction(
    anchor,
    *,
    prefer_cross_app_dependency: bool = True,
    allow_single_app_fallback: bool = True,
) -> str:
    """Build a per-run soft coverage instruction from an EnvProfile anchor."""
    if anchor is None:
        return ""
    operations = ", ".join(anchor.operations) if anchor.operations else "unspecified"
    lines = [
        f"Primary coverage anchor: {anchor.name} "
        f"(business API domain: {anchor.domain}).",
        f"Environment description: {anchor.description or 'not provided'}",
        f"Known operation families: {operations}.",
        (
            "Start by obtaining concrete successful business evidence from "
            "this anchor. API documentation and authentication do not count "
            "as using the anchor."
        ),
    ]
    if prefer_cross_app_dependency:
        lines.append(
            "Then strongly prefer a difficult cross-app workflow where a "
            "runtime output or condition from the anchor is consumed by "
            "another business app, or another business app supplies a "
            "dynamic input or control condition to the anchor. Prefer "
            "filtering, set reasoning, conditional mutation, and state "
            "verification. Never append an independent app action."
        )
    if allow_single_app_fallback:
        lines.append(
            "If no grounded cross-app dependency can be demonstrated, keep "
            "a coherent successful single-app workflow instead of forcing "
            "an unrelated application."
        )
    return "\n".join(lines)


def build_summarize_system_prompt(
    task_preference_instruction: str = "",
    max_tasks_per_trajectory: int = 10,
    structural_difficulty_instruction: str = "",
) -> str:
    """Build the summarization system prompt with full rules and EnvProfile preferences, prioritizing rules such as preserving trajectory domains."""
    return TASK_SUMMARIZE_SYSTEM_PROMPT.format(
        task_preference_instruction=task_preference_instruction,
        max_tasks_per_trajectory=max(1, int(max_tasks_per_trajectory)),
        structural_difficulty_instruction=(
            structural_difficulty_instruction or ""
        ).strip(),
    )


def build_summarize_user_prompt(
    trajectory_text: str,
    old_objectives_text: str = "",
    coverage_anchor_section: str = "",
) -> str:
    """Build the summarization user prompt: trajectory, Old Objectives, and closing instructions only."""
    if (old_objectives_text or "").strip():
        old_section = (
            "## Existing Tasks (Training Set or Already Generated)\n"
            "The following tasks **already exist** in the training set or have been generated earlier "
            "in this pipeline for this exploration seed.\n\n"
            + old_objectives_text.strip()
            + "\n\n"
            "### Hard Constraint (Read Carefully)\n"
            "- **DO NOT** generate queries that are **semantically identical** to any item above "
            "(including trivial rephrasings of the same user intent).\n"
            "- **Instead**, focus on extracting **implicit user needs** from the interaction trajectory "
            "that are **NOT** covered by the list above—novel goals the trajectory demonstrates without "
            "duplicating those objectives.\n"
            "- If the trajectory only supports the same goals as above, output **fewer** tasks or "
            "**none** rather than near-duplicates; prioritize **distinct** scenarios only when the "
            "trajectory genuinely supports them.\n"
        )
    else:
        old_section = ""
    evidence_instruction = ""
    if "## Verified Successful Workflow Evidence" in trajectory_text:
        evidence_instruction = (
            "The evidence below contains only verified successful actions. "
            "Generate each candidate from exactly one connected business "
            "component. The task must be standalone in a fresh environment: "
            "do not assume that transient objects created during exploration "
            "still exist, and do not add state changes the user did not ask "
            "for.\n\n"
        )
    supplemental_sections = "\n\n".join(
        section.strip()
        for section in (coverage_anchor_section, old_section)
        if section and section.strip()
    )
    return TASK_SUMMARIZE_USER_PROMPT.format(
        trajectory=evidence_instruction + trajectory_text,
        old_objectives_section=supplemental_sections,
    )
