#!/usr/bin/env python3
"""
Federated Learning Server for IoMT Hospital Network
Coordinates FL training across 4 ECG devices
"""

import argparse
import flwr as fl
from typing import List, Tuple, Dict, Optional
from flwr.common import Metrics, Parameters, Scalar
import numpy as np


def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """Aggregate evaluation metrics from clients"""
    # Multiply metric of each client by number of examples used
    losses = [num_examples * m["loss"] for num_examples, m in metrics]
    examples = [num_examples for num_examples, _ in metrics]

    # Aggregate and return custom metric (weighted average)
    return {"loss": sum(losses) / sum(examples)}


def fit_config(server_round: int) -> Dict[str, Scalar]:
    """Return training configuration for each round"""
    config = {
        "local_epochs": 1,  # Local epochs per round
        "batch_size": 256,
    }
    return config


def evaluate_config(server_round: int) -> Dict[str, Scalar]:
    """Return evaluation configuration"""
    return {"batch_size": 256}


class SaveModelStrategy(fl.server.strategy.FedAvg):
    """Custom strategy that saves global model after each round"""
    
    def __init__(self, out_dir="models_federated", *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.out_dir = out_dir
        import os
        os.makedirs(out_dir, exist_ok=True)
    
    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.FitRes]],
        failures: List[BaseException],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """Aggregate model weights using FedAvg and save"""
        
        # Call parent aggregate_fit
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(
            server_round, results, failures
        )
        
        if aggregated_parameters is not None:
            # Save aggregated model
            print(f"[Server] Saving round {server_round} aggregated parameters...")
            
            # Convert parameters to NumPy arrays
            aggregated_ndarrays = fl.common.parameters_to_ndarrays(aggregated_parameters)
            
            # Save to file
            import os
            save_path = os.path.join(self.out_dir, f"global_model_round_{server_round}.npz")
            np.savez(save_path, *aggregated_ndarrays)
            print(f"[Server] Saved to {save_path}")
        
        return aggregated_parameters, aggregated_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=50, help="Number of FL rounds (default: 50)")
    parser.add_argument("--min_clients", type=int, default=4, help="Minimum clients (devices)")
    parser.add_argument("--min_available", type=int, default=4, help="Minimum available clients")
    parser.add_argument("--server_address", default="0.0.0.0:8080")
    parser.add_argument("--out_dir", default="models_federated")
    parser.add_argument("--tls", action="store_true", help="Enable TLS encryption")
    parser.add_argument("--ca_cert", default="certificates/ca-cert.pem", help="CA certificate")
    parser.add_argument("--server_cert", default="certificates/server-cert.pem", help="Server certificate")
    parser.add_argument("--server_key", default="certificates/server-key.pem", help="Server private key")
    args = parser.parse_args()

    # Define strategy with model saving
    strategy = SaveModelStrategy(
        out_dir=args.out_dir,
        fraction_fit=1.0,  # Sample 100% of available clients for training
        fraction_evaluate=1.0,  # Sample 100% for evaluation
        min_fit_clients=args.min_clients,  # All 4 devices must participate
        min_evaluate_clients=args.min_clients,
        min_available_clients=args.min_available,  # Wait for all devices
        evaluate_metrics_aggregation_fn=weighted_average,
        on_fit_config_fn=fit_config,
        on_evaluate_config_fn=evaluate_config,
    )

    # Start Flower server
    print(f"[Server] Starting FL server on {args.server_address}")
    print(f"[Server] Waiting for {args.min_available} clients...")
    print(f"[Server] Training for {args.rounds} rounds")
    
    if args.tls:
        print(f"[Server] TLS enabled with mutual authentication")
        print(f"[Server]   CA cert: {args.ca_cert}")
        print(f"[Server]   Server cert: {args.server_cert}")
        
        # Verify certificate files exist
        import os
        for cert_file in [args.ca_cert, args.server_cert, args.server_key]:
            if not os.path.exists(cert_file):
                print(f"[ERROR] Certificate file not found: {cert_file}")
                print(f"[ERROR] Run: pwsh scripts/generate_certificates.ps1")
                exit(1)
        
        # Start server with TLS
        fl.server.start_server(
            server_address=args.server_address,
            config=fl.server.ServerConfig(num_rounds=args.rounds),
            strategy=strategy,
            certificates=(
                open(args.ca_cert, "rb").read(),       # CA certificate (for client verification)
                open(args.server_cert, "rb").read(),   # Server certificate
                open(args.server_key, "rb").read(),    # Server private key
            )
        )
    else:
        print(f"[Server] WARNING: TLS disabled - communication not encrypted!")
        fl.server.start_server(
            server_address=args.server_address,
            config=fl.server.ServerConfig(num_rounds=args.rounds),
            strategy=strategy,
        )


if __name__ == "__main__":
    main()
