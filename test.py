import requests

url = "http://127.0.0.1:5000/predict"
files = {"image": open("C:\\Documents\\STUDY\\Emerging Technology\\docker_app\\ww.png", "rb")}
response = requests.post(url, files=files)
print(response.json())
