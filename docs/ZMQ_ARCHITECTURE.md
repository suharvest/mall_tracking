# ZMQ Communication Architecture

This document explains the ZMQ communication architecture for the mall tracking system. The system uses a centralized **ZMQ Proxy** model to ensure reliable, decoupled, and scalable message passing between all services.

## 1. Architecture Diagram

The entire system's communication revolves around a central proxy service that acts as a message broker. Producers send messages to the proxy's "frontend," and the proxy broadcasts them to all consumers from its "backend."

```mermaid
graph TD
    subgraph "Producers (Connect to Frontend)"
        A[Ingest<br/>(PUB)]
        B[Detect<br/>(PUB)]
        C[Track<br/>(PUB)]
    end

    subgraph "ZMQ Proxy (mall_flow/comm/zmq_proxy.py)"
        P[Proxy Service]
        P -- BINDs --> D[Frontend (XSUB)<br/>ipc:///tmp/mall_frontend.zmq]
        P -- BINDs --> E[Backend (XPUB)<br/>ipc:///tmp/mall_backend.zmq]
    end

    subgraph "Consumers (Connect to Backend)"
        F[Detect<br/>(SUB)]
        G[Track<br/>(SUB)]
        H[API<br/>(SUB)]
    end

    A --> D
    B --> D
    C --> D

    E --> F
    E --> G
    E --> H
```

## 2. Key Components & Data Flow

*   **Producers**: Modules that generate data (e.g., `ingest`, `detect`, `track`).
    - They use `zmq.PUB` sockets.
    - They **CONNECT** to the proxy's single frontend endpoint (`ipc:///tmp/mall_frontend.zmq`).
    - They are responsible for publishing data under a specific topic.

*   **ZMQ Proxy (`mall_flow/comm/zmq_proxy.py`)**: The central message broker.
    - This is the **only** module that uses `BIND`.
    - It binds an `XSUB` socket to the frontend to receive messages from all producers.
    - It binds an `XPUB` socket to the backend to broadcast messages to all consumers.
    - It transparently forwards all messages from the frontend to the backend.

*   **Consumers**: Modules that process data (e.g., `detect`, `track`, `api`).
    - They use `zmq.SUB` sockets.
    - They **CONNECT** to the proxy's single backend endpoint (`ipc:///tmp/mall_backend.zmq`).
    - They subscribe to the specific topics they are interested in.

## 3. Connection Management: `zmq_utils.py`

To ensure consistency and correctness, all modules **must** use the helper functions provided in `mall_flow/utils/zmq_utils.py` to create their ZMQ sockets. This abstracts away the endpoint URIs and connection logic.

```python
# mall_flow/utils/zmq_utils.py

def create_pub_socket(context: zmq.Context) -> zmq.Socket:
    """Creates a PUB socket that connects to the proxy's frontend."""
    # ... implementation ...

def create_sub_socket(context: zmq.Context, topics: list[str]) -> zmq.Socket:
    """Creates a SUB socket connected to the proxy's backend."""
    # ... implementation ...
```

#### Example Usage in a Module
```python
# Example of how a module should create its sockets
from mall_flow.utils.zmq_utils import create_pub_socket, create_sub_socket
import zmq

context = zmq.Context.instance()

# To publish messages (connects to frontend)
publisher = create_pub_socket(context)

# To subscribe to topics (connects to backend)
# This module is interested in detections and frames
subscriber = create_sub_socket(context, topics=["detections.", "frames."])
```

## 4. Topic Standardization

A unified topic naming convention is used across the system:

-   **Frames**: `frames.{camera_id}`
-   **Detections**: `detections.{camera_id}`
-   **Tracks**: `tracks.{camera_id}`
-   **Coordinates**: `coordinates.{camera_id}`
-   **Analytics**: `analytics.{type}`

## 5. System Usage

### Recommended Startup: `run_all.py`
The `run_all.py` script is the recommended way to start the entire system. It ensures all modules are launched in the correct order.

```bash
python run_all.py
```
The script performs the following sequence:
1.  Starts the `zmq_proxy` service and waits for it to be ready.
2.  Starts all data processing modules (`ingest`, `detect`, `track`, etc.).
3.  Starts the FastAPI web server (`api/main.py`).

### Manual Startup (for Debugging)
If you need to run modules individually, you **must** follow this order:

```bash
# Terminal 1: Start the proxy FIRST
python -m mall_flow.comm.zmq_proxy

# Terminals 2, 3, ...: Start other modules in any order
python -m mall_flow.ingest.cam_ingest
python -m mall_flow.detect.yolo
python -m mall_flow.api.main
# ... etc
```

## 6. Benefits of This Architecture

-   **Eliminates Binding Conflicts**: Only the proxy binds to sockets. All other modules use `connect()`, so there are no "Address already in use" errors.
-   **Improved Reliability**: Centralized message routing ensures consistent message delivery and better error isolation.
-   **Simplified Modules**: Module code is simpler as it doesn't contain complex connection or fallback logic.
-   **Scalability & Maintainability**: It's easy to add new producers or consumers without affecting any other module.

## 7. Troubleshooting

-   **Symptom**: Modules hang on startup, complaining about connections.
    -   **Cause**: The `zmq_proxy` service is not running.
    -   **Solution**: Start the proxy first. Use `run_all.py` to avoid this issue.

-   **Symptom**: "Permission denied" errors on startup.
    -   **Cause**: Permissions issue with the `/tmp` directory where the `.zmq` socket files are created.
    -   **Solution**: Check and fix permissions for the `/tmp` directory.

-   **Symptom**: "Address in use" after a crash.
    -   **Cause**: Stale `.zmq` socket files were not cleaned up.
    -   **Solution**: Manually remove the files: `rm /tmp/mall_*.zmq`. 