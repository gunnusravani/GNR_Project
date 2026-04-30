import zipfile, os

zip_path = "SAM.zip"
extract_to = "./"

print("Exists:", os.path.exists(zip_path))

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    files = zip_ref.namelist()
    print("Files inside:", len(files))
    
    for f in files[:5]:
        print("Sample:", f)
    
    zip_ref.extractall(extract_to)

print("Done. Check folder:", extract_to)