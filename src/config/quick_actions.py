"""Centralized Configurable Quick Actions Configuration.

Allows instant prompt generation and standard pre-built queries for uploaded documents.
"""

QUICK_ACTIONS = [
    {
        "id": "summarize",
        "label": "📄 Summarize Document",
        "icon": "📄",
        "prompt": "Provide a comprehensive summary of the uploaded document, highlighting key findings, structure, and main takeaways."
    },
    {
        "id": "key_points",
        "label": "📌 Extract Key Points",
        "icon": "📌",
        "prompt": "Extract the primary key points, executive highlights, and critical conclusions from the document as bullet points."
    },
    {
        "id": "compare",
        "label": "📊 Compare Documents",
        "icon": "📊",
        "prompt": "Compare and contrast the uploaded documents across key criteria using a structured markdown comparison table."
    },
    {
        "id": "quiz",
        "label": "🧠 Generate Quiz",
        "icon": "🧠",
        "prompt": "Generate a 5-question comprehension quiz with answer keys based strictly on the facts presented in the document."
    },
    {
        "id": "action_items",
        "label": "📋 Action Items",
        "icon": "📋",
        "prompt": "Extract all explicit action items, deliverables, and assigned tasks found within the document."
    },
    {
        "id": "dates_events",
        "label": "📅 Dates & Events",
        "icon": "📅",
        "prompt": "List all important dates, deadlines, milestones, and chronological events mentioned in the document as a timeline table."
    },
    {
        "id": "people",
        "label": "👤 Key People",
        "icon": "👤",
        "prompt": "Identify and list all key people, stakeholders, authors, or individuals mentioned in the document along with their roles."
    },
    {
        "id": "contacts",
        "label": "📞 Contact Details",
        "icon": "📞",
        "prompt": "Extract all phone numbers, email addresses, websites, and contact details present in the document."
    },
    {
        "id": "organizations",
        "label": "🏢 Organizations",
        "icon": "🏢",
        "prompt": "Extract all company names, institutions, agencies, and organizations mentioned in the document."
    },
    {
        "id": "notes",
        "label": "📝 Study Notes",
        "icon": "📝",
        "prompt": "Generate well-organized, structured study notes covering all major concepts presented in the document."
    }
]
