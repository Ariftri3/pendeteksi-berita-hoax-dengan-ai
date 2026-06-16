import pandas as pd

detik = pd.read_csv('dataset/detik.csv')
hoax = pd.read_csv('dataset/turnbackhoax.csv')

detik['label'] = 'VALID'
hoax['label'] = 'HOAX'

df = pd.concat([detik, hoax], ignore_index=True)
df.to_csv('dataset/hoax_news.csv', index=False)

print("✅ Dataset gabungan dibuat!")
