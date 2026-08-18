import json
import time
from typing import List, Dict, Any, Tuple

class ExportService:
    """Utility service to export conversation transcripts and diagnostics into Markdown, Plain Text, and JSON."""

    @staticmethod
    def export_to_markdown(conversation_title: str, messages: List[Dict[str, Any]]) -> str:
        """Formats conversation messages into a clean Markdown document."""
        lines = [
            f"# {conversation_title}",
            f"*Exported on: {time.strftime('%Y-%m-%d %H:%M:%S')}*",
            "---",
            ""
        ]
        for msg in messages:
            role = "👤 **User**" if msg.get("role") == "user" else "🤖 **Assistant**"
            ts = msg.get("timestamp", "")
            lines.append(f"### {role} `[{ts}]`")
            lines.append("")
            lines.append(msg.get("content", ""))
            lines.append("")
            
            # Sources if available
            sources = msg.get("sources", [])
            if sources:
                lines.append("<details><summary><b>Sources Used</b></summary>")
                lines.append("")
                for idx, src in enumerate(sources, 1):
                    file_name = src.get("file", "Unknown")
                    ref = src.get("ref", "N/A")
                    score = src.get("score", 0.0)
                    chunk_id = src.get("id", "").split("_")[-1]
                    snippet = src.get("text", "")
                    lines.append(f"- **Source {idx}:** `{file_name}` (Ref: {ref}, Similarity: {score * 100:.1f}%, Chunk #{chunk_id})")
                    lines.append(f"  > {snippet[:200]}...")
                lines.append("</details>")
                lines.append("")
            lines.append("---")
            lines.append("")

        return "\n".join(lines)

    @staticmethod
    def export_to_txt(conversation_title: str, messages: List[Dict[str, Any]]) -> str:
        """Formats conversation messages into plain text."""
        lines = [
            f"=== {conversation_title.upper()} ===",
            f"Exported on: {time.strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 50,
            ""
        ]
        for msg in messages:
            role = "USER" if msg.get("role") == "user" else "ASSISTANT"
            ts = msg.get("timestamp", "")
            lines.append(f"[{ts}] {role}:")
            lines.append(msg.get("content", ""))
            sources = msg.get("sources", [])
            if sources:
                lines.append("  Sources:")
                for src in sources:
                    lines.append(f"    - {src.get('file')} ({src.get('ref')}, {src.get('score', 0.0)*100:.1f}%)")
            lines.append("-" * 40)
            lines.append("")

        return "\n".join(lines)

    @staticmethod
    def export_to_json(conversation_title: str, conversation_id: str, messages: List[Dict[str, Any]]) -> str:
        """Exports complete conversation and diagnostics telemetry to JSON."""
        data = {
            "conversation_id": conversation_id,
            "title": conversation_title,
            "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_messages": len(messages),
            "messages": messages
        }
        return json.dumps(data, indent=2)
