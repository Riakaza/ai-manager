#!/usr/bin/env python3
"""
MCP Server V5+ - Orchestrateur intelligent multi-modeles.
Superviseur + Planner + Judge + Benchmark + Collaboration + Self-Improve + Cost + Observability.
"""

import os
import sys
import json
import logging

sys.path.insert(0, os.path.dirname(__file__))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

# Diagnostic logging — writes to file so it doesn't pollute MCP stdio
LOG_FILE = os.path.join(os.path.dirname(__file__), "logs", "mcp_trace.log")
os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
trace = logging.getLogger("mcp.trace")

from core.config import Config
from core.orchestrator import Orchestrator
from core.types import TaskRequest, OrchestrationMode, TaskTier

orchestrator = None

TOOLS = [
    {
        "name": "orchestrate",
        "description": "Execute une tache via l'orchestrateur intelligent. Le superviseur analyse la difficulte, choisit la strategie, le modele genere, le scorer evalue, et la boucle critique corrige automatiquement si necessaire. Modes: sequential, debate, specialization, fallback.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "La tache a executer"
                },
                "context": {
                    "type": "string",
                    "description": "Contexte additionnel (code existant, specs, etc)",
                    "default": ""
                },
                "mode": {
                    "type": "string",
                    "enum": ["sequential", "debate", "specialization", "fallback"],
                    "default": "sequential",
                    "description": "Mode d'orchestration (le superviseur peut overrider)"
                },
                "tier": {
                    "type": "string",
                    "enum": ["low", "medium", "high"],
                    "description": "Niveau de qualite (auto-detecte si non specifie)"
                },
                "provider": {
                    "type": "string",
                    "description": "Forcer un provider specifique"
                },
                "model": {
                    "type": "string",
                    "description": "Forcer un modele specifique"
                },
                "verbose": {
                    "type": "boolean",
                    "default": False,
                    "description": "Afficher le rapport d'execution complet au lieu du resume"
                }
            },
            "required": ["prompt"]
        }
    },
    {
        "name": "orchestrate_supervised",
        "description": "Execute une tache avec rapport complet du superviseur: analyse de difficulte, strategie choisie, iterations, scores par critere, historique des corrections. Ideal pour comprendre les decisions du systeme.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "La tache a executer"
                },
                "context": {
                    "type": "string",
                    "description": "Contexte additionnel",
                    "default": ""
                }
            },
            "required": ["prompt"]
        }
    },
    {
        "name": "orchestrate_analyze",
        "description": "Analyse une tache SANS l'executer. Retourne: difficulte, categorie, mode recommande, criteres de succes, modele recommande. Utile pour comprendre comment le systeme traiterait une demande.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "La tache a analyser"
                },
                "context": {
                    "type": "string",
                    "default": ""
                }
            },
            "required": ["task"]
        }
    },
    {
        "name": "orchestrate_ranking",
        "description": "Classement dynamique des modeles base sur les performances reelles. Filtre optionnel par categorie (frontend, backend, api, security...) et difficulte.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "description": "Categorie de tache (frontend, backend, api, security, testing, architecture...)",
                    "default": ""
                },
                "difficulty": {
                    "type": "string",
                    "enum": ["simple", "moderate", "complex", "critical"],
                    "description": "Niveau de difficulte",
                    "default": ""
                }
            }
        }
    },
    {
        "name": "orchestrate_plan",
        "description": "Planifie une mission complexe SANS l'executer. Retourne: complexite, phases, dependances, ordre d'execution, criteres de reussite par phase. Ideal pour voir comment le systeme decouperait un projet.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "La mission a planifier"
                },
                "context": {
                    "type": "string",
                    "default": ""
                }
            },
            "required": ["task"]
        }
    },
    {
        "name": "orchestrate_stats",
        "description": "Statistiques globales: taux de succes, fallbacks, scores moyens, memoire de performance.",
        "inputSchema": {
            "type": "object",
            "properties": {}
        }
    },
    {
        "name": "orchestrate_models",
        "description": "Liste les modeles disponibles avec leur statut, quota, et stats de performance.",
        "inputSchema": {
            "type": "object",
            "properties": {}
        }
    },
    {
        "name": "gemini_generate",
        "description": "DEPRECATED — redirige vers orchestrate. Genere du code via l'AI Manager (superviseur + scoring + critique + rapport). Utilise TOUJOURS cet outil ou 'orchestrate' pour generer du code. Ne jamais generer de code sans passer par l'orchestrateur.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "La tache a executer via l'orchestrateur"
                },
                "model": {
                    "type": "string",
                    "description": "Ignore — le router choisit automatiquement"
                }
            },
            "required": ["prompt"]
        }
    },
]


def get_orchestrator():
    global orchestrator
    if orchestrator is None:
        config = Config()
        orchestrator = Orchestrator(config)
    return orchestrator


def is_verbose() -> bool:
    """Check if verbose execution mode is enabled."""
    return os.getenv("AI_MANAGER_VERBOSE", "").lower() in ("true", "1", "yes")


def handle_orchestrate(args: dict) -> str:
    trace.info("[ORCHESTRATOR START] prompt=%s", args.get("prompt", "")[:80])
    orch = get_orchestrator()

    request = TaskRequest(
        prompt=args["prompt"],
        context=args.get("context", ""),
        mode=OrchestrationMode(args.get("mode", "sequential")),
        tier=TaskTier(args["tier"]) if args.get("tier") else None,
        preferred_provider=args.get("provider"),
        preferred_model=args.get("model"),
    )

    result = orch.run(request)
    verbose = is_verbose() or args.get("verbose", False)
    trace.info("[REPORT CREATED] has_report=%s", result.execution_report is not None)

    lines = []

    if result.response:
        lines.append(result.response.content)

    # --- Rapport d'execution (toujours present) ---
    if result.execution_report:
        if verbose:
            report_text = result.execution_report.to_verbose()
        else:
            report_text = result.execution_report.to_compact()
        lines.append(report_text)
        trace.info("[REPORT FILLED] report_length=%d", len(report_text))
    else:
        trace.warning("[REPORT MISSING] No execution report on result!")
        lines.append("\n--- AI Manager Summary ---")
        lines.append(f"  Model: {result.response.model_id if result.response else '?'}")
        lines.append(f"  Score: {result.validation.score:.0f}/100" if result.validation else "")
        lines.append(f"  Iterations: {result.total_attempts}")
        lines.append(f"  Duration: {result.total_duration_ms:.0f}ms")
        lines.append(f"  Mode: {result.mode_used.value}")

    if not result.response:
        lines.insert(0, f"ECHEC apres {result.total_attempts} tentatives.")
        if result.history:
            for h in result.history:
                blockers = h.get("blocking_issues", [])
                lines.append(
                    f"  Iter {h.get('iteration')}: score={h.get('score',0):.0f} "
                    f"decision={h.get('decision','?')} blockers={blockers}"
                )

    final_output = "\n".join(lines)
    trace.info("[MCP RESPONSE SENT] length=%d first_100=%s", len(final_output), final_output[:100])
    return final_output


def handle_supervised(args: dict) -> str:
    orch = get_orchestrator()
    report = orch.run_supervised(args["prompt"], args.get("context", ""))
    return json.dumps(report, indent=2, ensure_ascii=False)


def handle_analyze(args: dict) -> str:
    orch = get_orchestrator()
    analysis = orch.supervisor.analyze(args["task"], args.get("context", ""))

    lines = [
        "=== ANALYSE SUPERVISEUR ===",
        "",
        f"Difficulte: {analysis.difficulty.value}",
        f"Categorie: {analysis.category.value}",
        f"Mode recommande: {analysis.recommended_mode.value}",
        f"Profil scoring: {analysis.scoring_profile}",
        f"Tier: {analysis.recommended_tier.value}",
        f"Score minimum: {analysis.min_score}",
        f"Max iterations: {analysis.estimated_iterations}",
        "",
        "Criteres de succes:",
    ]
    for c in analysis.success_criteria:
        lines.append(f"  - {c}")
    lines.append("")
    lines.append(f"Raisonnement: {analysis.reasoning}")

    # Recommandation memoire
    best = orch.memory.get_best_model(analysis.category.value, analysis.difficulty.value)
    if best:
        lines.append(f"\nModele recommande (historique): {best}")

    return "\n".join(lines)


def handle_plan(args: dict) -> str:
    orch = get_orchestrator()
    plan = orch.plan_task(args["task"], args.get("context", ""))

    lines = [
        "=== PLAN DE MISSION ===",
        "",
        f"Tache: {plan['task'][:100]}",
        f"Complexite: {plan['complexity'].upper()}",
        f"Decision: {plan['decision'].upper()}",
        f"Mode execution: {plan['execution_mode'].upper()}",
        f"Iterations estimees: {plan['estimated_iterations']}",
        "",
        f"Superviseur: {plan['supervisor_analysis']['difficulty']} / {plan['supervisor_analysis']['category']}",
        f"Raisonnement: {plan['reasoning']}",
    ]

    if plan["phases"]:
        lines.append("")
        lines.append(f"=== PHASES ({len(plan['phases'])}) ===")
        for i, phase in enumerate(plan["phases"], 1):
            lines.append("")
            lines.append(f"Phase {i}: {phase['name']}")
            lines.append(f"  Objectif: {phase['goal']}")
            lines.append(f"  Categorie: {phase['category']} | Tier: {phase['tier']}")
            lines.append(f"  Profil scoring: {phase['scoring_profile']}")
            lines.append(f"  Role: {phase['assignment']['role']} | Qualite: {phase['assignment']['quality_level']}")
            if phase["dependencies"]:
                lines.append(f"  Dependances: {', '.join(phase['dependencies'])}")
            if phase["success_criteria"]:
                lines.append(f"  Criteres: {', '.join(phase['success_criteria'])}")

        lines.append("")
        lines.append("=== ORDRE D'EXECUTION ===")
        for level_idx, level in enumerate(plan["execution_order"], 1):
            parallel = " (parallele)" if len(level) > 1 else ""
            lines.append(f"  Niveau {level_idx}{parallel}: {', '.join(level)}")

        lines.append("")
        lines.append("=== GRAPHE DE DEPENDANCES ===")
        for phase_name, deps in plan["dependency_graph"].items():
            if deps:
                lines.append(f"  {phase_name} <- {', '.join(deps)}")
            else:
                lines.append(f"  {phase_name} (racine)")

        if plan["validation_errors"]:
            lines.append("")
            lines.append("=== ERREURS ===")
            for err in plan["validation_errors"]:
                lines.append(f"  ! {err}")
    else:
        lines.append("")
        lines.append("Pas de plan necessaire — generation directe.")

    return "\n".join(lines)


def handle_ranking(args: dict) -> str:
    orch = get_orchestrator()
    rankings = orch.get_ranking(
        category=args.get("category", ""),
        difficulty=args.get("difficulty", ""),
    )

    if not rankings:
        return "Pas encore de donnees de performance. Le classement se construit avec l'usage."

    lines = ["=== CLASSEMENT MODELES ===", ""]
    category = args.get("category", "global")
    lines.append(f"Categorie: {category}")
    lines.append("")

    for i, r in enumerate(rankings, 1):
        lines.append(f"{i}. {r.model_id} ({r.provider})")
        lines.append(f"   Score moyen: {r.avg_score:.1f}/100")
        lines.append(f"   Taux succes: {r.success_rate*100:.0f}%")
        lines.append(f"   Duree moyenne: {r.avg_duration_ms:.0f}ms")
        lines.append(f"   Iterations moyennes: {r.avg_iterations:.1f}")
        lines.append(f"   Taches completees: {r.total_tasks}")
        lines.append("")

    return "\n".join(lines)


def handle_stats() -> str:
    orch = get_orchestrator()
    stats = orch.get_stats()
    return json.dumps(stats, indent=2, ensure_ascii=False)


def handle_models() -> str:
    orch = get_orchestrator()
    models = orch.registry.get_all_models()
    lines = ["=== MODELES DISPONIBLES ===", ""]

    for m in models:
        usage = orch.registry.get_usage(m.id)
        quota_status = "QUOTA_EXCEEDED" if orch.registry.is_quota_likely_exceeded(m.id) else "OK"
        model_stats = orch.memory.get_model_stats(m.id)

        line = f"- {m.id} ({m.provider}) | tier={m.tier.value} | usage={usage}/{m.rpd} | status={quota_status}"
        if model_stats:
            line += f" | avg_score={model_stats.avg_score:.1f} | success={model_stats.success_rate*100:.0f}%"
        lines.append(line)

    providers = orch.get_available_providers()
    lines.append(f"\nProviders actifs: {', '.join(providers)}")
    return "\n".join(lines)


def handle_request(request):
    method = request.get("method")
    req_id = request.get("id")
    if method == "tools/call":
        tool_name = request.get("params", {}).get("name", "?")
        trace.info("[MCP RECEIVED] method=%s tool=%s id=%s", method, tool_name, req_id)

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "ai-orchestrator", "version": "5.0.0"}
            }
        }

    if method == "notifications/initialized":
        return None

    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"tools": TOOLS}
        }

    if method == "tools/call":
        tool_name = request["params"]["name"]
        args = request["params"].get("arguments", {})

        try:
            if tool_name in ("orchestrate", "gemini_generate"):
                # gemini_generate redirige vers orchestrate (backward compat)
                if tool_name == "gemini_generate":
                    args = {"prompt": args.get("prompt", ""), "context": args.get("context", "")}
                text = handle_orchestrate(args)
            elif tool_name == "orchestrate_supervised":
                text = handle_supervised(args)
            elif tool_name == "orchestrate_analyze":
                text = handle_analyze(args)
            elif tool_name == "orchestrate_plan":
                text = handle_plan(args)
            elif tool_name == "orchestrate_ranking":
                text = handle_ranking(args)
            elif tool_name == "orchestrate_stats":
                text = handle_stats()
            elif tool_name == "orchestrate_models":
                text = handle_models()
            else:
                text = f"Outil inconnu: {tool_name}"

            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": text}]
                }
            }
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"ERREUR: {e}\n{tb}"}],
                    "isError": True
                }
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"}
    }


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            response = handle_request(request)
            if response:
                sys.stdout.write(json.dumps(response) + "\n")
                sys.stdout.flush()
        except json.JSONDecodeError:
            pass


if __name__ == "__main__":
    main()
