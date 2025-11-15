import flwr as fl


if __name__ == "__main__":
    print("🚀 Starting Federated Server on 0.0.0.0:8080 ...")
    # num_rounds controls number of federated learning rounds
    fl.server.start_server(server_address="0.0.0.0:8080", config={"num_rounds": 3})
