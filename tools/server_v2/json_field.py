#!/usr/bin/env python3
"""In một trường của file JSON (dùng trong run_v2.sh). Dùng: json_field.py <file> <khóa>; rỗng nếu thiếu."""
import json
import sys

value = json.load(open(sys.argv[1], encoding="utf-8")).get(sys.argv[2], "")
print(value)
