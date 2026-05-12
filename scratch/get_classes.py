import zipfile
import re

zip_path = r'c:\Users\TECH CLUB\Desktop\Ai Project uni\flower dataset.zip'
with zipfile.ZipFile(zip_path, 'r') as z:
    names = z.namelist()
    classes = set()
    for name in names:
        match = re.match(r'^train/([^/]+)/', name)
        if match:
            classes.add(match.group(1))
    print(f"Found classes: {sorted(list(classes))}")
