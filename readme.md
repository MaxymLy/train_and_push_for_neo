namespaces/* замінити на *	

гілка main, а не master	

Тримати активними з'єднання з портами під час роботою зі скриптом	
	kubectl port-forward -n mlflow svc/mlflow-postgres-postgresql 5432:5432
	kubectl port-forward svc/mlflow 5000 -n mlflow
	kubectl port-forward svc/minio 9000:9000 -n mlflow
	kubectl port-forward -n monitoring svc/prometheus-prometheus-pushgateway 9091:9091
	
Додати правильний лінк на свій прометеус	

	http://prometheus-server.monitoring.svc.cluster.local:9090
