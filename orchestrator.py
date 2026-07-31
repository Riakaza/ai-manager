#!/usr/bin/env python3
"""
AI Manager V1 - Orchestration Gemini avec validation automatique
Utilise google-genai SDK 2.x (nouvelle API)
"""

import os
from typing import Optional
from dotenv import load_dotenv
from google import genai
from anthropic import AnthropicBedrock
from rich.console import Console
from rich.panel import Panel

load_dotenv()

console = Console()

class AIManager:
    def __init__(self, gemini_api_key: str = None, aws_region: str = None):
        # Gemini
        self.gemini_key = gemini_api_key or os.getenv("GEMINI_API_KEY")
        if not self.gemini_key:
            raise ValueError("❌ GEMINI_API_KEY non trouvée. Ajoute-la dans .env")
        
        self.client = genai.Client(api_key=self.gemini_key)
        
        # Claude via AWS Bedrock (optionnel)
        self.claude_client = None
        self.aws_region = aws_region or os.getenv("AWS_REGION") or "us-west-2"
        
        try:
            self.claude_client = AnthropicBedrock(
                aws_region=self.aws_region
            )
            console.print(f"[green]✓ Claude via AWS Bedrock activé (région: {self.aws_region})[/green]")
        except Exception as e:
            console.print(f"[yellow]⚠️ Claude via AWS Bedrock non disponible: {e}[/yellow]")
            console.print(f"[dim]Assure-toi que tes credentials AWS sont configurés (~/.aws/credentials ou env vars)[/dim]")
        
        self.attempt_count = 0
        self.max_attempts = 3
        self.history = []
        
    def _ask_claude_to_improve_prompt(self, original_task: str, failed_prompt: str, failed_output: str, errors: list) -> str:
        """Claude lit l'erreur et rédige un meilleur prompt"""
        
        error_message = "\n".join(errors) if errors else "Le résultat n'est pas satisfaisant"
        
        # Model ID pour AWS Bedrock (Sonnet - bon rapport qualité/prix)
        model_id = "us.anthropic.claude-sonnet-4-20250514-v1:0"
        
        try:
            message = self.claude_client.messages.create(
                model=model_id,
                max_tokens=500,
                messages=[{
                    "role": "user",
                    "content": f"""Tu es un expert en prompt engineering. Analyse pourquoi cette tentative a échoué et rédige un prompt AMÉLIORÉ.

TÂCHE ORIGINALE: {original_task}

PROMPT QUI A ÉCHOUÉ:
{failed_prompt}

SORTIE INVALIDE:
{failed_output[:300]}

ERREURS DÉTECTÉES:
{error_message}

Ton job: Réécris le prompt pour que Gemini génère du code VALIDE.

Réponds UNIQUEMENT avec le nouveau prompt, rien d'autre. Pas d'explications."""
                }]
            )
            
            return message.content[0].text
        except Exception as e:
            console.print(f"[red]Erreur Claude (Bedrock): {e}[/red]")
            raise
    
    def _select_model(self, task: str) -> str:
        """Choisit le meilleur modèle selon la tâche"""
        task_lower = task.lower()
        
        # Production/complexe → meilleure qualité (mais plus lent)
        production_keywords = [
            "authentification", "jwt", "security", "encryption", "production", 
            "saas", "api", "database", "auth", "session", "token", "payment",
            "stripe", "oauth", "sensitive", "critical", "vulnerable"
        ]
        
        if any(keyword in task_lower for keyword in production_keywords):
            return "gemini-3.5-flash"
        
        # Code simple/prototype → plus rapide
        if any(word in task_lower for word in ["quick", "simple", "test", "function", "utility", "helper", "prototype"]):
            return "gemini-3.1-flash-lite"
        
        # Default: équilibre qualité/vitesse
        return "gemini-3.1-flash-lite"
    
    def _build_prompt(self, task: str, context: str = "") -> str:
        """Construit un prompt optimisé pour Gemini"""
        base = f"""Tu es un expert en développement. Ta réponse doit être du code prêt à utiliser, sans explications inutiles.

TÂCHE: {task}"""
        
        if context:
            base += f"\n\nCONTEXTE: {context}"
        
        base += "\n\nRègle: Réponds UNIQUEMENT avec du code valide. Pas d'intro, pas de conclusion."
        return base
    
    def _validate_output(self, output: str) -> dict:
        """Valide le résultat (structure simple pour V1)"""
        validation = {
            "is_valid": False,
            "errors": [],
            "warnings": []
        }
        
        # Check 1: Le résultat n'est pas vide
        if not output or len(output.strip()) < 10:
            validation["errors"].append("Résultat trop court ou vide")
            return validation
        
        # Check 2: Cherche du code (au moins des parenthèses/accolades)
        if not any(char in output for char in ["(", "{", "def ", "class ", "import "]):
            validation["warnings"].append("Pas de structure de code détectée")
        
        # Check 3: Pas d'erreur classique
        error_keywords = ["error", "traceback", "exception", "failed", "invalid"]
        if any(keyword in output.lower() for keyword in error_keywords):
            validation["errors"].append("Présence de mots-clés d'erreur")
            return validation
        
        validation["is_valid"] = True
        return validation
    
    def ask(self, task: str, context: str = "") -> Optional[str]:
        """Demande à Gemini, valide, et réessaie si nécessaire"""
        self.attempt_count = 0
        self.history = []
        
        # Choix automatique du meilleur modèle
        model = self._select_model(task)
        console.print(f"[dim]📊 Modèle: {model}[/dim]")
        
        while self.attempt_count < self.max_attempts:
            self.attempt_count += 1
            
            # Affichage du statut
            with console.status(f"[cyan]Tentative {self.attempt_count}/{self.max_attempts}...[/]"):
                prompt = self._build_prompt(task, context)
                
                try:
                    response = self.client.models.generate_content(
                        model=model,
                        contents=prompt
                    )
                    output = response.text
                except Exception as e:
                    console.print(f"[red]Erreur API Gemini: {e}[/]")
                    self.history.append({"attempt": self.attempt_count, "error": str(e)})
                    continue
            
            # Validation
            validation = self._validate_output(output)
            self.history.append({
                "attempt": self.attempt_count,
                "output_length": len(output),
                "validation": validation
            })
            
            if validation["is_valid"]:
                console.print(f"[green]✓ Succès en {self.attempt_count} tentative(s)[/]")
                return output
            else:
                console.print(f"[yellow]✗ Tentative {self.attempt_count} échouée[/]")
                for error in validation["errors"]:
                    console.print(f"  [red]→ {error}[/]")
                for warning in validation["warnings"]:
                    console.print(f"  [yellow]⚠ {warning}[/]")
        
        console.print("[red]❌ Max tentatives atteint[/]")
        return None
    
    def ask_with_claude(self, task: str, context: str = "") -> Optional[str]:
        """
        V2: Gemini génère, Claude supervise et améliore si nécessaire
        """
        if not self.claude_client:
            console.print("[yellow]⚠️ Claude non disponible. Utilise ask() à la place.[/yellow]")
            return self.ask(task, context)
        
        self.attempt_count = 0
        self.history = []
        
        model = self._select_model(task)
        console.print(f"[dim]📊 Modèle: {model} (avec supervision Claude)[/dim]")
        
        original_task = task
        current_prompt = self._build_prompt(task, context)
        
        while self.attempt_count < self.max_attempts:
            self.attempt_count += 1
            
            with console.status(f"[cyan]Tentative {self.attempt_count}/{self.max_attempts}...[/]"):
                try:
                    response = self.client.models.generate_content(
                        model=model,
                        contents=current_prompt
                    )
                    output = response.text
                except Exception as e:
                    console.print(f"[red]Erreur API Gemini: {e}[/]")
                    self.history.append({"attempt": self.attempt_count, "error": str(e)})
                    continue
            
            # Validation
            validation = self._validate_output(output)
            self.history.append({
                "attempt": self.attempt_count,
                "output_length": len(output),
                "validation": validation,
                "model": model
            })
            
            if validation["is_valid"]:
                console.print(f"[green]✓ Succès en {self.attempt_count} tentative(s)[/]")
                return output
            else:
                console.print(f"[yellow]✗ Tentative {self.attempt_count} échouée[/]")
                for error in validation["errors"]:
                    console.print(f"  [red]→ {error}[/]")
                
                # Claude améliore le prompt si ce n'est pas la dernière tentative
                if self.attempt_count < self.max_attempts:
                    console.print(f"[cyan]→ Claude améliore le prompt...[/]")
                    try:
                        improved_prompt = self._ask_claude_to_improve_prompt(
                            original_task,
                            current_prompt,
                            output,
                            validation["errors"]
                        )
                        current_prompt = improved_prompt
                        console.print(f"[green]✓ Prompt amélioré[/]")
                    except Exception as e:
                        console.print(f"[yellow]⚠️ Claude n'a pas pu améliorer: {e}[/]")
                        break
        
        console.print("[red]❌ Max tentatives atteint[/]")
        return None
    
    def summary(self) -> dict:
        """Retourne les stats de la dernière exécution"""
        return {
            "total_attempts": self.attempt_count,
            "success": self.attempt_count <= self.max_attempts,
            "history": self.history
        }


# === EXEMPLE D'UTILISATION ===
if __name__ == "__main__":
    manager = AIManager()
    
    console.print(Panel("[bold cyan]🤖 AI Manager V2 (Gemini + Claude)[/bold cyan]", expand=False))
    
    # Exemple 1: Utiliser Gemini seul (V1)
    console.print("\n[bold]Exemple 1: V1 (Gemini seul)[/bold]")
    result = manager.ask(
        "Crée une classe Python avec __init__ et une méthode greet()"
    )
    
    if result:
        console.print(Panel(result[:500] + "..." if len(result) > 500 else result, title="Résultat V1"))
        console.print(f"[dim]Stats: {manager.summary()}[/dim]")
    
    # Exemple 2: Utiliser Gemini + Claude (V2)
    console.print("\n[bold]Exemple 2: V2 (Gemini + Claude supervision)[/bold]")
    result2 = manager.ask_with_claude(
        "Crée une fonction pour valider un email avec regex"
    )
    
    if result2:
        console.print(Panel(result2[:500] + "..." if len(result2) > 500 else result2, title="Résultat V2"))
        console.print(f"[dim]Stats: {manager.summary()}[/dim]")