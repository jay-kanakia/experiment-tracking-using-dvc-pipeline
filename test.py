import yaml

with open('./params.yaml','r') as file:
    params=yaml.safe_load(file)

for param,value in params.items():
   for key,val in value.items():
       print(key,val)