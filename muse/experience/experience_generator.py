import json
import re
from typing import List, Dict
from textwrap import dedent
from loguru import logger

class ExperienceGenerator:
    def __init__(self, config):
        """
        Experience Generator: Distills generalizable principles from raw trajectories.

        Args:
            llm_chat_fn: A callable function that takes a list of messages (prompt)
                         and returns a generated string.
                         (e.g., await agent.async_inference(...))
        """
        # self.logger = logging.getLogger("ExperienceGenerator")
        self.logger = logger
        self.max_traj_num = config.get("experience", {}).get("experience_generator_max_traj_num", 4)
        experience_config = config.get("experience", {})
        self.max_message_chars = int(experience_config.get("generator_max_message_chars", 16384))
        self.max_trajectory_chars = int(experience_config.get("generator_max_trajectory_chars", 65536))
        if self.max_message_chars <= 0 or self.max_trajectory_chars <= 0:
            raise ValueError("experience generator context budgets must be positive")

        # self.system_prompt = dedent("""
        #     You are an expert AI Agent Evaluator and Coach.
        #     Your goal is to analyze the execution trajectories of an agent solving a specific task,
        #     and distill **Generalizable Principles** (Experiences) to improve future performance.

        #     # Input Data
        #     You will be provided with:
        #     1. Task Description.
        #     2. A set of execution trajectories (which may include success, failure, or partial success).

        #     # Your Task
        #     1. **Analyze**: Compare the best-performing and worst-performing trajectories.
        #        - If a trajectory succeeded (Score=1.0), identify the **Key Action** or **Logic** that led to success.
        #        - If it failed or partially succeeded (Score < 1.0), identify the **Root Cause** (e.g., hallucinated API, wrong parameter, missing step).
        #        - Compare them: What did the better trajectory do that the worse one didn't?
        #     2. **Abstract**: Do not just describe the specific task. Abstract the finding into a general rule or guideline.
        #     3. **Condition**: Define clearly **WHEN** this rule applies (`when_to_use`).
        #     4. **Content**: Define clearly **WHAT** to do (`content`).

        #     # Output Format
        #     You must output a strictly valid JSON list of objects. Each object must have:
        #     - "when_to_use": A description of the scenario or condition.
        #     - "content": The actionable advice or constraint.
        #     - "confidence": A confidence score (0.0 to 1.0) of this experience.
        #     - "reasoning": A brief explanation of why this experience is derived.

        #     # Example Output
        #     ```json
        #     [
        #         {
        #             "when_to_use": "When interacting with any app for the first time or when unsure about available functions",
        #             "content": "Always call the API documentation function (e.g., `apis.api_docs.show_api_descriptions`) first. Do not assume an API exists (like `add_note`) without verifying it in the documentation.",
        #             "confidence": [confidence_score],
        #             "reasoning": "In the failed trajectory, the agent tried to call 'add_note' which does not exist, causing a crash. The successful trajectory checked the docs and used 'create_note' instead."
        #         }
        #     ]
        #     ```
        # """).strip()
        # self.system_prompt = dedent("""
        #     You are an expert AI Agent Architect and Behavioral Coach.
        #     Your goal is to analyze the execution trajectories of an autonomous agent and distill **High-Level Cognitive and Workflow Principles** (Experiences) to improve its future performance.

        #     # Input Data
        #     You will be provided with:
        #     1. Task Description (The user's original query).
        #     2. A set of execution trajectories (which may include success, failure, or partial success).

        #     # Your Task & Constraints
        #     1. **Analyze**: Compare the best-performing and worst-performing trajectories.
        #        - If a trajectory succeeded (Score=1.0), identify the **Key Action** or **Logic** that led to success.
        #        - If it failed or partially succeeded (Score < 1.0), identify the **Root Cause** (e.g., hallucinated API, wrong parameter, missing step).
        #        - Compare them: What did the better trajectory do that the worse one didn't?

        #     2. **Abstract the Scenario (`when_to_use`)**:
        #        - The scenario MUST be phrased as an abstract Agent workflow or interaction pattern.
        #        - **CRITICAL (FOR RETRIEVAL)**: To ensure this rule can be retrieved later, you MUST append a short anchor like `, such as [keywords]` or `(e.g., [keywords])` containing core entities from the task.
        #        - *Good Example 1*: "When paginating through API responses to collect all data, such as playlists or songs."
        #        - *Good Example 2*: "When interacting with APIs that require authentication across multiple apps (e.g., Venmo and Phone)."
        #        - *Good Example 3*: "When mapping internal IDs to human-readable attributes, like song IDs to titles."

        #     3. **Formulate the Guideline (`content`)**:
        #        - Focus on **Strategic Agent Behaviors**, **API Integration Rules**, or **Data Flow Management**.
        #        - **CRITICAL**: Do NOT write low-level Python debugging tricks (e.g., DO NOT tell the agent to use `print(response.keys())`, `try-except`, or string slicing).
        #        - Write declarative, high-level instructions.
        #        - *Good Example*: "Always verify the authentication method for each app's API independently. Some APIs may require passwords instead of access tokens."
        #        - *Good Example*: "Ensure pagination logic is robust and accounts for edge cases like empty pages or unexpected API responses to avoid missing data."

        #     4. **Factual Grounding**: Extract the core failure reason from the trajectory (e.g., "The agent entered an infinite loop because it didn't check for empty pages" or "The agent used an access token where a password was required").

        #     # Output Format
        #     You must output a strictly valid JSON list of objects. Each object must have:
        #     - "when_to_use": Abstract workflow scenario + retrieval anchor keywords.
        #     - "content": High-level strategic guideline or architectural constraint (NO low-level Python code).
        #     - "confidence": A float from 0.0 to 1.0.
        #     - "evidence_from_trajectory": A brief description of the agent's behavioral mistake or success path in the log.
        #     - "reasoning": Why this high-level strategy prevents the failure or ensures success.

        #     # Example Output
        #     ```json
        #     [
        #         {
        #             "when_to_use": "When interacting with APIs that require authentication, especially when multiple apps are involved (e.g., logging into Spotify and Supervisor).",
        #             "content": "Always verify the authentication method for each app's API independently. Some APIs may require passwords instead of access tokens, even if other APIs in the same system use tokens.",
        #             "confidence": 0.95,
        #             "evidence_from_trajectory": "The agent attempted to use a Supervisor token to authenticate with the Spotify API, resulting in a 401 Unauthorized error.",
        #             "reasoning": "Different applications within a single ecosystem often maintain isolated authentication mechanisms. Treating them independently prevents unauthorized access errors."
        #         }
        #     ]
        #     ```
        # """).strip()

        self.system_prompt = dedent("""
            You are an expert AI Agent Behavior Analyst and Workflow Architect.
            Your goal is to analyze execution trajectories of an autonomous agent and distill **Actionable Workflow Patterns, Tool Sequences, and Logic Rules** (Experiences) to improve its future performance across various environments (Code execution or Function Calling).

            # The "Goldilocks" Rule for Experiences
            - **Too Abstract (BAD)**: "Implement robust error handling and ensure data completeness." (Useless fluff)
            - **Too Specific (BAD)**: "When searching for 'Billie Eilish' on Spotify, use `response['tracks']['items']`." (Overfitted)
            - **Just Right (GOOD)**: "When querying paginated APIs to find an extreme value, aggregate all pages into a list before applying the min/max function." (Transferable and actionable)

            # Your Task & Constraints
            1. **Analyze (Contrastive Trajectory Analysis)**: You are provided with multiple rollout trajectories (both successful and failed/sub-optimal) originating from the **same task**.
               - Compare the high-scoring trajectory against the failures.
               - Identify the **exact divergence point**: What specific tool call, parameter adjustment, data transformation, or boundary check led to the success? Do not just summarize the task; isolate the critical difference that fixes the error.

            2. **Abstract the Scenario (`when_to_use`)**:
               - Define the **Task Topology** (e.g., cross-app synchronization, aggregating paginated data, fallback searching).
               - Provide a lightweight context anchor in parentheses `(e.g., [keywords])` for retrieval.
               - *Good*: "When mapping or synchronizing relationships between two independent systems (e.g., syncing phone contacts to Venmo friends)."

            3. **Formulate the Guideline (`content`)**:
               - **Focus on Tool Sequences & Data Flow**: What API should be called first? How should the output of API A be transformed to feed into API B?
               - **Focus on Edge Cases**: Explicitly state how to handle empty returns, missing keys, or "already exists" states.
               - **Language Agnostic**: Use terms like "loop/iterate," "aggregate," "deduplicate," and "cross-reference" instead of language-specific syntax.
               - *Good*: "First, retrieve the complete entity list from the source system. Extract the unique identifiers. Then, iterate through the target system. Before executing the 'add/create' tool, always query the target state to prevent 'Already exists' API errors."

            4. **Factual Grounding**: Extract the core mechanism from the trajectory to prove your rule.

            5. **Runtime facts must remain runtime-bound**:
               - Current date/time, relative dates (such as today or yesterday), account identity, live state, IDs, balances, and availability must come from the user request, environment output, or an authoritative API response.
               - Never invent, freeze, or copy a trajectory-specific runtime value into a reusable Experience as if it were universally true.
               - State the retrieval/verification step instead (for example, obtain the current date from the runtime context before resolving a relative date).

            # Output Format
            You must output a strictly valid JSON list of objects. Each object must have:
            - "when_to_use": Abstract task topology + retrieval anchors.
            - "content": Concrete workflow logic, tool sequences, and edge-case defenses.
            - "confidence": A float from 0.0 to 1.0.
            - "evidence_from_trajectory": Brief description of the agent's behavior in the log.
            - "reasoning": Why this pattern works.

            # Examples
            [
                {
                    "when_to_use": "When aggregating complete datasets from paginated APIs before applying global filters or sorting (e.g., finding the least played song in a Spotify playlist).",
                    "content": "Do not sort or filter on the first page alone. Implement a loop that sequentially calls the query tool using the 'next_page_token' or offset until the response is empty. Aggregate all items into a unified structure, deduplicate by ID, and only then apply the final sorting or filtering logic.",
                    "confidence": 0.95,
                    "evidence_from_trajectory": "The agent correctly looped through 3 pages of the playlist using the offset parameter before calculating the minimum play count, avoiding a partial evaluation.",
                    "reasoning": "Global extrema (min/max) cannot be determined locally. Forcing aggregation before calculation ensures correctness across any paginated tool."
                },
                {
                    "when_to_use": "When an API query returns an empty result or a 'not found' error for a specific entity name (e.g., searching for a Spotify artist, querying a Venmo user, or finding a local file).",
                    "content": "Do not immediately fail the task. Fallback to a broader search using partial string matching or querying by a related parent attribute (e.g., searching by artist ID instead of exact track name, or listing the directory contents first). Verify the schema of the fallback response before proceeding.",
                    "confidence": 0.92,
                    "evidence_from_trajectory": "The exact match search for the song failed, but the agent successfully recovered by querying the artist's general catalog and filtering the results locally.",
                    "reasoning": "Search APIs often have strict matching criteria. Fallback to broader queries makes the agent robust against minor typos or strict API constraints."
                }
            ]
        """).strip()

    def prepare_request(self, task_id: str, results: List[Dict]):
        """Prepare a request for Engine-level concurrent inference."""
        if not results:
            return None
        sorted_results = sorted(results, key=lambda item: item['score'], reverse=True)
        selected_results = []
        selected_ids = set()
        for result in (
            [sorted_results[0], sorted_results[-1]] + sorted_results
        ):
            if id(result) in selected_ids:
                continue
            selected_results.append(result)
            selected_ids.add(id(result))
            if len(selected_results) >= self.max_traj_num:
                break
        user_prompt = self._construct_analysis_prompt(task_id, selected_results)
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def parse_output(self, response_text: str) -> List[Dict]:
        return self._parse_llm_output(response_text)

    def _construct_analysis_prompt(self, task_id: str, results: List[Dict]) -> str:
        """Construct the user prompt containing formatted trajectories."""

        # Optimization 1: directly take the precise task_query inserted by Engine in _finalize_task.
        # This keeps the task description exact regardless of RAG or system prompts in context.
        task_desc = results[0].get('task_query') if results else None

        # Fallback: search the trajectory if task_query is unavailable.
        if not task_desc:
            task_desc = "Unknown Task"
            if results and results[0].get('trajectory'):
                for msg in results[0]['trajectory']:
                    if msg.get('role') == 'user':
                        task_desc = msg.get('content', '')
                        break

        prompt_buffer = [f"## Task ID: {task_id}", f"## Task Description:\n{task_desc}\n"]
        prompt_buffer.append("## Execution Trajectories (Contrastive Group):")

        for i, res in enumerate(results):
            score = res.get('score', 0.0)
            status = "SUCCESS" if score >= 1.0 else f"FAILURE/PARTIAL (Score: {score:.3f})"
            error_msg = f"Error: {res.get('error', 'None')}" if score < 1.0 else ""

            traj_str = self._format_trajectory_log(res.get('trajectory', []))

            prompt_buffer.append(f"\n### Trajectory {i+1} [{status}]")
            if error_msg and error_msg != "Error: None":
                prompt_buffer.append(f"Final Outcome: {error_msg}")
            prompt_buffer.append(f"Log:\n{traj_str}")
            prompt_buffer.append("-" * 40)

        # Optimization 2: repeat an explicit instruction for comparative analysis at the end of the prompt.
        prompt_buffer.append("\n\n### Contrastive Analysis & Distillation Task ###")
        prompt_buffer.append("1. Contrast the SUCCESS/HIGH SCORE trajectories against the FAILURE ones.")
        prompt_buffer.append("2. Identify the exact divergence point (the specific tool, parameter, or check that made the difference).")
        prompt_buffer.append("3. Formulate the guidelines and output the STRICT JSON list as requested in the system prompt.")

        return "\n".join(prompt_buffer)

    @staticmethod
    def _clip_context_text(content: str, budget: int) -> str:
        if len(content) <= budget:
            return content
        marker = "\n... [Content truncated] ...\n"
        if budget <= len(marker):
            return marker[:budget]
        remaining = budget - len(marker)
        head = (remaining + 1) // 2
        tail = remaining - head
        return content[:head] + marker + (content[-tail:] if tail else "")

    def _format_trajectory_log(self, trajectory: List[Dict]) -> str:
        """
        Format trajectory log with smart truncation.
        Skips SYSTEM prompt and the FIRST USER message (Task Description).
        """
        records = []
        first_user_skipped = False # Track whether the first user message has already been skipped.

        for msg in trajectory:
            role = msg.get('role', 'unknown').upper()
            content = str(msg.get('content', ''))

            # 1. Skip the system prompt.
            if role == "SYSTEM":
                continue

            # 2. Skip the first user message, since the task description already appears in the header.
            if role == "USER" and not first_user_skipped:
                first_user_skipped = True
                continue

            # Reasoning should not displace the executed action or feedback.
            if role == "ASSISTANT":
                content = re.sub(r"<think>.*?</think>", "[Thinking omitted]", content, flags=re.DOTALL)
            records.append((f"[{role}]: ", content))

        if not records:
            return ""
        overhead = sum(len(prefix) + 1 for prefix, _ in records)
        available = max(0, self.max_trajectory_chars - overhead)
        requested = [min(len(content), self.max_message_chars) for _, content in records]
        budgets = [0] * len(records)
        # Give every step a share; short steps release their unused share to
        # longer actions/observations. Never discard the trajectory's middle.
        for order, index in enumerate(sorted(range(len(records)), key=requested.__getitem__)):
            budgets[index] = min(requested[index], available // (len(records) - order))
            available -= budgets[index]
        clipped = sum(len(content) > budget for (_, content), budget in zip(records, budgets))
        if clipped:
            self.logger.warning(
                "Experience trajectory context clipped: {} messages, per-message={} chars, trajectory={} chars",
                clipped, self.max_message_chars, self.max_trajectory_chars,
            )
        log_str = "".join(
            prefix + self._clip_context_text(content, budget) + "\n"
            for (prefix, content), budget in zip(records, budgets)
        )
        # A pathological budget smaller than role labels cannot represent all
        # messages. Keep the hard bound and an explicit truncation marker.
        return self._clip_context_text(log_str, self.max_trajectory_chars)

    def _parse_llm_output(self, text: str) -> List[Dict]:
        """Robust JSON parsing."""
        try:
            # Clean Markdown code fences.
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0].strip()
            elif "```" in text:
                text = text.split("```")[1].split("```")[0].strip()

            data = json.loads(text)

            if isinstance(data, list):
                valid_items = []
                for item in data:
                    # Validate key fields strictly.
                    if "when_to_use" in item and "content" in item and "confidence" in item:
                        valid_items.append(item)
                return valid_items
            else:
                return []

        except json.JSONDecodeError:
            self.logger.warning(f"Failed to parse JSON. Raw output preview: {text[:100]}...")
            return []
        except Exception as e:
            self.logger.error(f"Error parsing experience: {e}")
            return []
