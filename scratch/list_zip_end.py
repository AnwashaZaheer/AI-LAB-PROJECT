import zipfile

zip_path = r'c:\Users\TECH CLUB\Desktop\Ai Project uni\flower dataset.zip'
with zipfile.ZipFile(zip_path, 'r') as z:
    names = z.namelist()
    print(f"Total files: {len(names)}")
    print("Last 100 files:")
    for name in names[-100:]:
        print(name)
