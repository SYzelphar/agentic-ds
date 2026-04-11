"""
Python Execution Engine.
Safely runs generated code in an isolated namespace and captures all output.
"""

import sys
import io
import traceback
import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class ExecutionResult:
    """Structured result from a code execution attempt."""
    success: bool
    stdout: str = ""
    stderr: str = ""
    exception: str = ""
    return_value: Any = None
    plots_generated: bool = False

    def to_summary(self) -> str:
        """Human-readable summary for the Reviewer agent."""
        parts = []
        if self.success:
            parts.append("✅ Execution succeeded.")
        else:
            parts.append("❌ Execution failed.")

        if self.stdout:
            parts.append(f"STDOUT:\n{self.stdout.strip()}")
        if self.stderr:
            parts.append(f"STDERR:\n{self.stderr.strip()}")
        if self.exception:
            parts.append(f"EXCEPTION:\n{self.exception.strip()}")
        if self.plots_generated:
            parts.append("📊 Plot(s) were saved to the outputs/ directory.")

        return "\n\n".join(parts) if parts else "No output produced."


class PythonRunner:
    """
    Executes Python code strings in a controlled namespace.
    Captures stdout, stderr, and exceptions cleanly.
    """

    def __init__(self, output_dir: str = "outputs"):
        self.output_dir = output_dir
        self._setup_namespace()

    def _setup_namespace(self) -> dict:
        """
        Build a pre-populated execution namespace with common data science libs.
        """
        import importlib

        ns = {"__builtins__": __builtins__, "__name__": "__main__"}

        # Pre-import common libraries so generated code doesn't need to import them
        safe_imports = {
            "pd": "pandas",
            "np": "numpy",
            "plt": "matplotlib.pyplot",
            "sns": "seaborn",
            "sklearn": "sklearn",
        }

        for alias, module in safe_imports.items():
            try:
                mod = importlib.import_module(module)
                ns[alias] = mod
                # Also make the full name available
                ns[module.split(".")[0]] = importlib.import_module(module.split(".")[0])
            except ImportError:
                logger.debug(f"Optional library not available: {module}")

        self._base_namespace = ns
        return ns

    def run(self, code: str) -> ExecutionResult:
        """
        Execute a string of Python code.

        Args:
            code: The Python source code to execute.

        Returns:
            ExecutionResult with all captured output and status.
        """
        logger.info("Executing generated code...")

        # Redirect stdout and stderr
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        captured_stdout = io.StringIO()
        captured_stderr = io.StringIO()

        # Fresh namespace per execution (inherits base libs)
        namespace = dict(self._base_namespace)
        namespace["OUTPUT_DIR"] = self.output_dir

        # Patch matplotlib to save instead of showing (avoids display issues)
        patched_code = self._patch_matplotlib_show(code)

        success = False
        exception_text = ""
        return_value = None
        plots_generated = False

        try:
            sys.stdout = captured_stdout
            sys.stderr = captured_stderr

            exec(compile(patched_code, "<generated_code>", "exec"), namespace)
            success = True

            # Check if any plot files were created
            import os
            if any(f.endswith((".png", ".svg", ".jpg")) for f in os.listdir(self.output_dir) if os.path.isfile(os.path.join(self.output_dir, f))):
                plots_generated = True

            # Capture last expression value if any
            return_value = namespace.get("_result", None)

        except Exception:
            exception_text = traceback.format_exc()
            logger.warning(f"Code execution error:\n{exception_text}")

        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr

        result = ExecutionResult(
            success=success,
            stdout=captured_stdout.getvalue(),
            stderr=captured_stderr.getvalue(),
            exception=exception_text,
            return_value=return_value,
            plots_generated=plots_generated,
        )

        logger.info(f"Execution complete — success={success}")
        return result

    def _patch_matplotlib_show(self, code: str) -> str:
        """
        Replace plt.show() with plt.savefig() so plots are saved to disk
            instead of trying to open a GUI window.
        """
        import re
        import os

        os.makedirs(self.output_dir, exist_ok=True)

        # Use forward slashes to avoid regex escape issues on Windows
        safe_output_dir = self.output_dir.replace("\\", "/")

        # Use a lambda so the replacement string is never interpreted as a regex template
        def make_replacement(match):
            return (
                f"import os as _os; _os.makedirs('{safe_output_dir}', exist_ok=True); "
                f"plt.savefig('{safe_output_dir}/plot_{{_plot_idx}}.png', "
                f"bbox_inches='tight', dpi=150); plt.close(); _plot_idx += 1"
            )

        preamble = "_plot_idx = 0\n"
        patched = re.sub(r"\bplt\.show\(\)", make_replacement, code)
        return preamble + patched