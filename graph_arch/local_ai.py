"""Local AI Model integration (Apple Silicon MLX) connected to SynapseMemory."""

from __future__ import annotations

from dataclasses import dataclass, field
import glob
import json
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Any, Optional

from .dynamic_registry import normalize_synapse_name
from .schema import FOUNDATIONAL_INTENTS
from .synapse_memory import SynapseMemory

DEFAULT_MODEL_ID = "mlx-community/Qwen2.5-3B-Instruct-4bit"
_HF_HUB_CACHE = Path.home() / ".cache" / "huggingface" / "hub"
_DEFAULT_MLX_PYTHON = Path("/Users/vishnuvarma/qwen-env/bin/python")

SYNAPSE_MEMORY_SYSTEM_INSTRUCTION = (
    "IBD has a persistent Synapse Memory Layer containing the names of all currently "
    "registered synapse types. You must consult this memory before selecting or proposing "
    "a new synapse type. Do not assume that the available relationship vocabulary is "
    "limited to the names supplied in the current prompt."
)


@dataclass(slots=True)
class AIDecision:
    action: str  # "reuse" | "propose"
    synapse_name: str
    semantic_definition: str = ""
    applicable_intents: tuple[str, ...] = ("FUNCTION",)
    memory_query: str = ""
    memory_matches: list[str] = field(default_factory=list)
    step1_input_tokens: int = 0
    step2_input_tokens: int = 0
    memory_guided_input_tokens: int = 0
    full_vocabulary_input_tokens: int = 0
    inference_ms: float = 0.0
    raw_responses: list[str] = field(default_factory=list)


def resolve_local_model_path(model_id: str = DEFAULT_MODEL_ID) -> Optional[Path]:
    """Return local HuggingFace snapshot directory if the model is already cached."""
    repo_dir = _HF_HUB_CACHE / f"models--{model_id.replace('/', '--')}"
    snapshots = sorted(glob.glob(str(repo_dir / "snapshots" / "*")))
    if snapshots:
        snap = Path(snapshots[-1])
        if (snap / "config.json").exists():
            return snap
    return None


def _extract_json_obj(text: str) -> dict[str, Any]:
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        snippet = text[start : end + 1]
        try:
            obj = json.loads(snippet)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return {}


class _InProcessMLXRuntime:
    """Runs quantized MLX inference directly on Apple Silicon GPU."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID) -> None:
        import mlx.core as mx
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler

        self.mx = mx
        self._generate = generate
        self._sampler = make_sampler(temp=0.0)
        local_snap = resolve_local_model_path(model_id)
        load_target = str(local_snap) if local_snap is not None else model_id
        self.model_source = load_target
        self.model_id = model_id
        self.device = str(mx.default_device())
        self.model, self.tokenizer = load(load_target)

    def format_prompt(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text))

    def chat(self, system_prompt: str, user_prompt: str, max_tokens: int = 128) -> tuple[str, int]:
        prompt = self.format_prompt(system_prompt, user_prompt)
        in_tokens = self.count_tokens(prompt)
        out = self._generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=self._sampler,
            verbose=False,
        )
        return out.strip(), in_tokens


class _SubprocessMLXRuntime:
    """Persistent worker bridge when caller Python lacks mlx_lm (routes to qwen-env)."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, python_bin: Optional[Path] = None) -> None:
        env_py = os.environ.get("IBD_MLX_PYTHON")
        self.python_bin = Path(env_py) if env_py else (python_bin or _DEFAULT_MLX_PYTHON)
        if not self.python_bin.exists():
            raise RuntimeError(
                f"MLX runtime not available in current Python and '{self.python_bin}' not found."
            )
        self.model_id = model_id
        self.device = "Device(gpu, 0)"
        self._proc: Optional[subprocess.Popen[str]] = None
        self._start_worker()

    def _start_worker(self) -> None:
        worker_code = (
            "import json, sys\n"
            "from graph_arch.local_ai import _InProcessMLXRuntime\n"
            f"rt = _InProcessMLXRuntime({self.model_id!r})\n"
            "print(json.dumps({'ready': True, 'device': rt.device, 'source': rt.model_source}), flush=True)\n"
            "for line in sys.stdin:\n"
            "    req = json.loads(line)\n"
            "    if req.get('cmd') == 'chat':\n"
            "        out, tok = rt.chat(req['sys'], req['usr'], req.get('max_tokens', 128))\n"
            "        print(json.dumps({'out': out, 'in_tokens': tok}), flush=True)\n"
            "    elif req.get('cmd') == 'count':\n"
            "        p = rt.format_prompt(req['sys'], req['usr'])\n"
            "        print(json.dumps({'in_tokens': rt.count_tokens(p)}), flush=True)\n"
        )
        self._proc = subprocess.Popen(
            [str(self.python_bin), "-c", worker_code],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            cwd=str(Path(__file__).resolve().parent.parent),
        )
        assert self._proc.stdout is not None
        ready_line = self._proc.stdout.readline()
        info = json.loads(ready_line)
        self.device = info.get("device", self.device)
        self.model_source = info.get("source", self.model_id)

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._proc is None or self._proc.poll() is not None:
            self._start_worker()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        return json.loads(self._proc.stdout.readline())

    def count_tokens(self, text: str) -> int:
        res = self._rpc({"cmd": "count", "sys": "", "usr": text})
        return int(res["in_tokens"])

    def format_and_count(self, system_prompt: str, user_prompt: str) -> int:
        res = self._rpc({"cmd": "count", "sys": system_prompt, "usr": user_prompt})
        return int(res["in_tokens"])

    def chat(self, system_prompt: str, user_prompt: str, max_tokens: int = 128) -> tuple[str, int]:
        res = self._rpc({"cmd": "chat", "sys": system_prompt, "usr": user_prompt, "max_tokens": max_tokens})
        return str(res["out"]), int(res["in_tokens"])

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            self._proc.wait(timeout=5)
            self._proc = None


class LocalSynapseAI:
    """Local MLX instruction model integrated with IBD's persistent SynapseMemory."""

    def __init__(
        self,
        synapse_memory: SynapseMemory,
        model_id: str = DEFAULT_MODEL_ID,
    ) -> None:
        self.synapse_memory = synapse_memory
        self.model_id = model_id
        self.system_instruction = SYNAPSE_MEMORY_SYSTEM_INSTRUCTION
        self._runtime: Any = self._init_runtime(model_id)

    @staticmethod
    def _init_runtime(model_id: str) -> Any:
        try:
            import mlx_lm  # noqa: F401
            return _InProcessMLXRuntime(model_id=model_id)
        except ImportError:
            return _SubprocessMLXRuntime(model_id=model_id)

    @property
    def device(self) -> str:
        return str(getattr(self._runtime, "device", "unknown"))

    @property
    def model_source(self) -> str:
        return str(getattr(self._runtime, "model_source", self.model_id))

    # --- Memory Interface Exposed to the AI ---
    def consult_memory(self, action: str, query_or_name: str = "") -> dict[str, Any]:
        """Execute a SynapseMemory operation requested by the AI."""
        act = action.strip().lower()
        if act == "search_memory":
            return {"action": act, "results": self.synapse_memory.search(query_or_name, limit=8)}
        if act == "retrieve_relevant":
            return {"action": act, "results": self.synapse_memory.retrieve_relevant(query_or_name, limit=8)}
        if act == "check_exists":
            return {"action": act, "exists": self.synapse_memory.exists(query_or_name), "name": query_or_name}
        if act == "get_all_synapses":
            return {"action": act, "results": self.synapse_memory.get_all()}
        return {"action": "retrieve_relevant", "results": self.synapse_memory.retrieve_relevant(query_or_name, limit=8)}

    def generate(self, system_prompt: str, user_prompt: str, max_tokens: int = 128) -> str:
        out, _ = self._runtime.chat(system_prompt, user_prompt, max_tokens=max_tokens)
        return out

    def count_prompt_tokens(self, system_prompt: str, user_prompt: str) -> int:
        if hasattr(self._runtime, "format_prompt"):
            p = self._runtime.format_prompt(system_prompt, user_prompt)
            return self._runtime.count_tokens(p)
        return self._runtime.format_and_count(system_prompt, user_prompt)

    def resolve_relationship(
        self,
        subject: str,
        predicate_phrase: str,
        obj: str,
        evidence: str = "",
    ) -> AIDecision:
        """Consult SynapseMemory via the AI to reuse an existing type or propose a new one."""
        t0 = time.perf_counter()

        # Turn 1: AI generates concise synonym search terms for SynapseMemory (NO full vocabulary in prompt)
        sys_step1 = (
            f"{self.system_instruction}\n"
            "Output ONLY 5 comma-separated simple relationship synonyms (verbs/prepositions) to search SynapseMemory."
        )
        usr_step1 = f"Relationship: {predicate_phrase}"
        out1, in_tok1 = self._runtime.chat(sys_step1, usr_step1, max_tokens=32)
        parsed1 = _extract_json_obj(out1)

        req_action = str(parsed1.get("action", "retrieve_relevant"))
        req_query = str(parsed1.get("query") or parsed1.get("name") or out1).strip()
        # Always include the normalized raw predicate alongside AI synonyms for high recall
        combined_query = f"{req_query}, {normalize_synapse_name(predicate_phrase)}"

        mem_res = self.consult_memory(
            "retrieve_relevant" if req_action == "get_all_synapses" else req_action,
            combined_query,
        )
        if "results" in mem_res:
            matches = list(mem_res["results"])
        elif mem_res.get("exists"):
            matches = [normalize_synapse_name(str(mem_res.get("name", "")))]
        else:
            matches = self.synapse_memory.retrieve_relevant(combined_query, limit=8)

        # Turn 2: AI sees ONLY retrieved SynapseMemory matches and selects or proposes
        intents_csv = ", ".join(FOUNDATIONAL_INTENTS)
        sys_step2 = (
            f"{self.system_instruction}\n"
            "Reuse a retrieved synapse name if semantically equivalent, otherwise propose a concise snake_case verb.\n"
            f"Intents: {intents_csv}.\n"
            'JSON: {"action":"select_synapse","synapse_name":"<name>"} OR '
            '{"action":"propose_synapse","canonical_name":"<verb>","semantic_definition":"<1-sentence>","applicable_intents":["INTENT"]}'
        )
        usr_step2 = (
            f"Triple: ({subject}) --[{predicate_phrase}]--> ({obj})\n"
            f"SynapseMemory matches ({len(matches)}): {', '.join(matches) if matches else 'none'}"
        )
        out2, in_tok2 = self._runtime.chat(sys_step2, usr_step2, max_tokens=110)
        parsed2 = _extract_json_obj(out2)

        # Apples-to-apples full-vocabulary baseline using the exact same decision schema
        full_vocab = self.synapse_memory.get_all()
        usr_full_baseline = (
            f"Triple: ({subject}) --[{predicate_phrase}]--> ({obj})\n"
            f"Complete Synapse Vocabulary ({len(full_vocab)}): {', '.join(full_vocab)}"
        )
        full_vocab_tokens = self.count_prompt_tokens(sys_step2, usr_full_baseline)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        act2 = str(parsed2.get("action", "")).lower()

        if act2 == "select_synapse":
            chosen = normalize_synapse_name(str(parsed2.get("synapse_name", "")))
            if chosen and self.synapse_memory.exists(chosen):
                return AIDecision(
                    action="reuse",
                    synapse_name=chosen,
                    memory_query=req_query,
                    memory_matches=matches,
                    step1_input_tokens=in_tok1,
                    step2_input_tokens=in_tok2,
                    memory_guided_input_tokens=in_tok1 + in_tok2,
                    full_vocabulary_input_tokens=full_vocab_tokens,
                    inference_ms=round(elapsed_ms, 2),
                    raw_responses=[out1, out2],
                )

        proposed = normalize_synapse_name(
            str(parsed2.get("canonical_name") or parsed2.get("synapse_name") or predicate_phrase)
        )
        # Guard: if AI proposed a name that already exists in SynapseMemory, reuse it!
        if proposed and self.synapse_memory.exists(proposed):
            return AIDecision(
                action="reuse",
                synapse_name=proposed,
                memory_query=req_query,
                memory_matches=matches,
                step1_input_tokens=in_tok1,
                step2_input_tokens=in_tok2,
                memory_guided_input_tokens=in_tok1 + in_tok2,
                full_vocabulary_input_tokens=full_vocab_tokens,
                inference_ms=round(elapsed_ms, 2),
                raw_responses=[out1, out2],
            )

        # Clean up overly verbose verb_object proposals if predicate is a crisp 1-2 word verb
        pred_norm = normalize_synapse_name(predicate_phrase)
        if pred_norm and "_" not in pred_norm and proposed.startswith(pred_norm + "_"):
            proposed = pred_norm

        raw_intents = parsed2.get("applicable_intents") or ["FUNCTION"]
        valid_intents = tuple(
            dict.fromkeys(
                str(i).strip().upper()
                for i in raw_intents
                if str(i).strip().upper() in FOUNDATIONAL_INTENTS
            )
        ) or ("FUNCTION",)

        definition = str(
            parsed2.get("semantic_definition")
            or f"Relationship '{proposed}' expressing '{predicate_phrase}' between entities."
        ).strip()

        return AIDecision(
            action="propose",
            synapse_name=proposed or pred_norm,
            semantic_definition=definition,
            applicable_intents=valid_intents,
            memory_query=req_query,
            memory_matches=matches,
            step1_input_tokens=in_tok1,
            step2_input_tokens=in_tok2,
            memory_guided_input_tokens=in_tok1 + in_tok2,
            full_vocabulary_input_tokens=full_vocab_tokens,
            inference_ms=round(elapsed_ms, 2),
            raw_responses=[out1, out2],
        )

    def close(self) -> None:
        if hasattr(self._runtime, "close"):
            self._runtime.close()
