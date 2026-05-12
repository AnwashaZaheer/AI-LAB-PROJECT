import os
import pandas as pd

base_path = r'c:\Users\TECH CLUB\Desktop\Ai Project uni\flower_dataset_temp\train'
classes = ['daisy', 'dandelion', 'rose']

data = []
for cls in classes:
    cls_path = os.path.join(base_path, cls)
    for img in os.listdir(cls_path):
        if img.lower().endswith(('.jpg', '.jpeg', '.png')):
            data.append({
                'filename': os.path.join(cls_path, img),
                'label': cls
            })

df = pd.DataFrame(data)
df.to_csv(r'c:\Users\TECH CLUB\Desktop\Ai Project uni\flower_dataset.csv', index=False)
print(f"Created flower_dataset.csv with {len(df)} images across {len(classes)} classes.")
