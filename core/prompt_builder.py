"""Construction intelligente de prompts selon le contexte."""

from core.types import OrchestrationMode


SYSTEM_TEMPLATES = {
    "code": "Tu es un expert en developpement. Reponds UNIQUEMENT avec du code valide, bien structure et pret a utiliser. Pas d'explications sauf si demande.",
    "critique": "Tu es un revieweur de code strict. Analyse le code fourni et liste les problemes: bugs, failles de securite, mauvaises pratiques, suggestions d'amelioration. Sois precis et concis.",
    "test": "Tu es un expert en tests. Genere des tests unitaires complets couvrant les cas normaux, les cas limites et les cas d'erreur.",
    "architecture": "Tu es un architecte logiciel. Propose une architecture claire, modulaire et maintenable. Explique tes choix.",
    "improve": "Le code precedent a ete juge insuffisant. Voici les erreurs detectees:\n{errors}\n\nReecris le code en corrigeant TOUS les problemes mentionnes.",
}


class PromptBuilder:
    def __init__(self):
        self._templates = dict(SYSTEM_TEMPLATES)

    def register_template(self, name: str, template: str):
        self._templates[name] = template

    def build(self, task: str, context: str = "", role: str = "code") -> str:
        system = self._templates.get(role, self._templates["code"])
        parts = [system, "", f"TACHE: {task}"]
        if context:
            parts.append(f"\nCONTEXTE:\n{context}")
        return "\n".join(parts)

    def build_critique(self, original_task: str, code: str) -> str:
        return self.build(
            task=f"Critique ce code genere pour la tache: {original_task}",
            context=f"CODE A EVALUER:\n```\n{code}\n```",
            role="critique",
        )

    def build_improvement(self, task: str, previous_code: str, errors: list[str]) -> str:
        error_text = "\n".join(f"- {e}" for e in errors)
        system = self._templates["improve"].format(errors=error_text)
        return f"{system}\n\nTACHE ORIGINALE: {task}\n\nCODE PRECEDENT:\n```\n{previous_code}\n```\n\nReponds avec le code corrige uniquement."

    def build_debate_proposal(self, task: str, context: str = "") -> str:
        return self.build(task, context, role="code")

    def build_debate_counter(self, task: str, proposal: str) -> str:
        return self.build(
            task=f"Critique cette proposition pour la tache: {task}",
            context=f"PROPOSITION:\n```\n{proposal}\n```\n\nIdentifie les faiblesses et propose des corrections specifiques.",
            role="critique",
        )

    def build_debate_synthesis(self, task: str, proposal: str, critique: str) -> str:
        return self.build(
            task=task,
            context=f"PROPOSITION INITIALE:\n```\n{proposal}\n```\n\nCRITIQUE:\n{critique}\n\nProduis la version finale en integrant les corrections pertinentes.",
            role="code",
        )
