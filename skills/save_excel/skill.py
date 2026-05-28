import os
from datetime import datetime

import pandas as pd

from config import OUTPUT_DIR
from skills.base import BaseSkill


class SaveExcelSkill(BaseSkill):
    name = "save_excel"

    def execute(self, state):
        os.makedirs(OUTPUT_DIR, exist_ok=True)

        news_data = state.get("news_data", {})
        summary = state.get("summary", "")

        keywords = news_data.get("keywords", [])
        if isinstance(keywords, list):
            keywords = ", ".join(keywords)

        df = pd.DataFrame([{
            "title": news_data.get("title", ""),
            "keywords": keywords,
            "content": news_data.get("content", ""),
            "time": news_data.get("time", ""),
            "summary": summary,
        }])

        filename = f"output_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
        filepath = os.path.join(OUTPUT_DIR, filename)
        df.to_excel(filepath, index=False, engine="openpyxl")

        return {
            "excel_path": filepath,
            "output_json": {
                "type": "news",
                "title": news_data.get("title", ""),
                "keywords": keywords,
                "content": news_data.get("content", ""),
                "time": news_data.get("time", ""),
                "summary": summary,
                "excel_file": filename,
            },
        }
