#!/usr/bin/env python3
"""
Test script to verify refactored calib module functionality.

This script tests:
1. Subscription to reid.* topics instead of tracks.*
2. Correct handling of reid message format
3. Coordinate projection functionality
4. Published projection.* message format
5. Error handling and logging
"""

import json
import time
import logging
import threading
from typing import Dict, List, Any, Optional
import numpy as np
import zmq
import msgpack
import cv2
from colorama import init, Fore, Style

# Initialize colorama for colored output
init(autoreset=True)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CalibModuleTester:
    """Test suite for calib module refactoring."""
    
    def __init__(self):
        self.context = zmq.Context()
        self.test_results = {
            'subscription_test': False,
            'message_format_test': False,
            'projection_test': False,
            'output_format_test': False,
            'error_handling_test': False
        }
        self.received_messages = []
        self.stop_flag = threading.Event()
        
    def print_header(self, text: str):
        """Print section header."""
        print(f"\n{Fore.CYAN}{'='*60}")
        print(f"{Fore.CYAN}{text:^60}")
        print(f"{Fore.CYAN}{'='*60}{Style.RESET_ALL}\n")
        
    def print_test_result(self, test_name: str, passed: bool, details: str = ""):
        """Print test result with color coding."""
        status = f"{Fore.GREEN}✓ PASSED" if passed else f"{Fore.RED}✗ FAILED"
        print(f"{test_name:.<50} {status}{Style.RESET_ALL}")
        if details:
            print(f"  {Fore.YELLOW}Details: {details}{Style.RESET_ALL}")
            
    def create_test_reid_message(self, camera_id: str = "HallWide", track_id: int = 1) -> Dict[str, Any]:
        """Create a test reid message."""
        return {
            'camera_id': camera_id,
            'track_id': track_id,
            'global_id': 100 + track_id,
            'bbox': [100, 150, 200, 300],  # [x1, y1, x2, y2]
            'confidence': 0.95,
            'frame_idx': 1000,
            'timestamp': time.time(),
            'feature_vector': np.random.randn(256).tolist()  # Mock feature vector
        }
        
    def test_subscription(self) -> bool:
        """Test if calib module subscribes to reid.* topics."""
        self.print_header("Testing Topic Subscription")
        
        # Create a temporary subscriber to monitor calib module subscriptions
        monitor_socket = self.context.socket(zmq.SUB)
        monitor_socket.connect("ipc:///tmp/mall_backend.zmq")
        monitor_socket.setsockopt_string(zmq.SUBSCRIBE, "projection")
        
        # Create publisher to send test reid messages
        pub_socket = self.context.socket(zmq.PUB)
        pub_socket.connect("ipc:///tmp/mall_frontend.zmq")
        
        time.sleep(1)  # Allow connections to establish
        
        try:
            # Send test reid messages
            cameras = ["HallWide", "HallSeg", "PC", "PF", "Showroom"]
            for camera_id in cameras:
                topic = f"reid.{camera_id}"
                message = self.create_test_reid_message(camera_id)
                
                logger.info(f"Publishing test message to {topic}")
                pub_socket.send_multipart([
                    topic.encode('utf-8'),
                    msgpack.packb(message, use_bin_type=True)
                ])
                
            # Wait for projection messages
            received_cameras = set()
            timeout = time.time() + 5  # 5 second timeout
            
            while time.time() < timeout and len(received_cameras) < len(cameras):
                try:
                    if monitor_socket.poll(100):  # 100ms timeout
                        parts = monitor_socket.recv_multipart()
                        if len(parts) >= 2:
                            topic = parts[-2].decode('utf-8')
                            if topic.startswith("projection."):
                                camera_id = topic.split('.')[1]
                                received_cameras.add(camera_id)
                                logger.info(f"Received projection for camera: {camera_id}")
                except Exception as e:
                    logger.error(f"Error receiving message: {e}")
                    
            # Check results
            if len(received_cameras) == len(cameras):
                self.test_results['subscription_test'] = True
                self.print_test_result("Topic Subscription", True, 
                                     f"Received projections from all {len(cameras)} cameras")
            else:
                self.print_test_result("Topic Subscription", False,
                                     f"Only received from {len(received_cameras)}/{len(cameras)} cameras: {received_cameras}")
                
        finally:
            pub_socket.close()
            monitor_socket.close()
            
        return self.test_results['subscription_test']
        
    def test_message_format_handling(self) -> bool:
        """Test if calib module correctly handles reid message format."""
        self.print_header("Testing Reid Message Format Handling")
        
        pub_socket = self.context.socket(zmq.PUB)
        pub_socket.connect("ipc:///tmp/mall_frontend.zmq")
        
        sub_socket = self.context.socket(zmq.SUB)
        sub_socket.connect("ipc:///tmp/mall_backend.zmq")
        sub_socket.setsockopt_string(zmq.SUBSCRIBE, "projection")
        
        time.sleep(1)
        
        try:
            # Test various message formats
            test_cases = [
                {
                    'name': 'Standard reid message',
                    'message': self.create_test_reid_message("HallWide", 1),
                    'should_pass': True
                },
                {
                    'name': 'Reid message with missing global_id',
                    'message': {
                        'camera_id': 'HallWide',
                        'track_id': 2,
                        'bbox': [50, 50, 150, 200],
                        'confidence': 0.9,
                        'timestamp': time.time()
                    },
                    'should_pass': False
                },
                {
                    'name': 'Reid message with invalid bbox',
                    'message': {
                        'camera_id': 'HallWide',
                        'track_id': 3,
                        'global_id': 103,
                        'bbox': [100, 200],  # Invalid: should have 4 values
                        'confidence': 0.85,
                        'timestamp': time.time()
                    },
                    'should_pass': False
                }
            ]
            
            results = []
            for test_case in test_cases:
                topic = f"reid.{test_case['message'].get('camera_id', 'HallWide')}"
                
                logger.info(f"Testing: {test_case['name']}")
                pub_socket.send_multipart([
                    topic.encode('utf-8'),
                    msgpack.packb(test_case['message'], use_bin_type=True)
                ])
                
                # Check if we receive a projection
                received = False
                if sub_socket.poll(2000):  # 2 second timeout
                    parts = sub_socket.recv_multipart()
                    received = True
                    
                expected = test_case['should_pass']
                passed = received == expected
                results.append(passed)
                
                self.print_test_result(
                    f"  {test_case['name']}", 
                    passed,
                    f"Expected {'projection' if expected else 'no projection'}, "
                    f"got {'projection' if received else 'no projection'}"
                )
                
            # Overall test passes if all individual tests pass
            self.test_results['message_format_test'] = all(results)
            
        finally:
            pub_socket.close()
            sub_socket.close()
            
        return self.test_results['message_format_test']
        
    def test_coordinate_projection(self) -> bool:
        """Test coordinate projection functionality."""
        self.print_header("Testing Coordinate Projection")
        
        pub_socket = self.context.socket(zmq.PUB)
        pub_socket.connect("ipc:///tmp/mall_frontend.zmq")
        
        sub_socket = self.context.socket(zmq.SUB)
        sub_socket.connect("ipc:///tmp/mall_backend.zmq")
        sub_socket.setsockopt_string(zmq.SUBSCRIBE, "projection")
        
        time.sleep(1)
        
        try:
            # Send reid message with known coordinates
            message = self.create_test_reid_message("HallWide", 1)
            message['bbox'] = [320, 240, 420, 440]  # Center of typical 640x480 frame
            
            topic = "reid.HallWide"
            pub_socket.send_multipart([
                topic.encode('utf-8'),
                msgpack.packb(message, use_bin_type=True)
            ])
            
            # Receive projection
            if sub_socket.poll(3000):
                parts = sub_socket.recv_multipart()
                if len(parts) >= 2:
                    data = msgpack.unpackb(parts[-1], raw=False, strict_map_key=False)
                    
                    # Check projection result
                    required_fields = ['world_x', 'world_y', 'camera_id', 'track_id', 
                                     'global_id', 'timestamp']
                    
                    all_fields_present = all(field in data for field in required_fields)
                    
                    if all_fields_present:
                        # Verify coordinates are reasonable
                        world_x = data['world_x']
                        world_y = data['world_y']
                        
                        # Check if coordinates are within reasonable bounds
                        # (assuming world coordinates in meters, typical mall size)
                        if -50 <= world_x <= 50 and -50 <= world_y <= 50:
                            self.test_results['projection_test'] = True
                            self.print_test_result(
                                "Coordinate Projection", True,
                                f"World coords: ({world_x:.2f}, {world_y:.2f})"
                            )
                        else:
                            self.print_test_result(
                                "Coordinate Projection", False,
                                f"Unreasonable world coords: ({world_x}, {world_y})"
                            )
                    else:
                        missing = [f for f in required_fields if f not in data]
                        self.print_test_result(
                            "Coordinate Projection", False,
                            f"Missing fields: {missing}"
                        )
                else:
                    self.print_test_result(
                        "Coordinate Projection", False,
                        "Invalid message format received"
                    )
            else:
                self.print_test_result(
                    "Coordinate Projection", False,
                    "No projection received (timeout)"
                )
                
        finally:
            pub_socket.close()
            sub_socket.close()
            
        return self.test_results['projection_test']
        
    def test_output_message_format(self) -> bool:
        """Test the format of published projection messages."""
        self.print_header("Testing Output Message Format")
        
        pub_socket = self.context.socket(zmq.PUB)
        pub_socket.connect("ipc:///tmp/mall_frontend.zmq")
        
        sub_socket = self.context.socket(zmq.SUB)
        sub_socket.connect("ipc:///tmp/mall_backend.zmq")
        sub_socket.setsockopt_string(zmq.SUBSCRIBE, "projection")
        
        time.sleep(1)
        
        try:
            # Send multiple reid messages
            cameras = ["HallWide", "PC", "Showroom"]
            for i, camera_id in enumerate(cameras):
                message = self.create_test_reid_message(camera_id, i+1)
                topic = f"reid.{camera_id}"
                
                pub_socket.send_multipart([
                    topic.encode('utf-8'),
                    msgpack.packb(message, use_bin_type=True)
                ])
                
            # Collect projection messages
            projections = []
            timeout = time.time() + 3
            
            while time.time() < timeout and len(projections) < len(cameras):
                if sub_socket.poll(100):
                    parts = sub_socket.recv_multipart()
                    if len(parts) >= 2:
                        topic = parts[-2].decode('utf-8')
                        data = msgpack.unpackb(parts[-1], raw=False, strict_map_key=False)
                        projections.append((topic, data))
                        
            # Verify message format
            all_valid = True
            for topic, data in projections:
                # Check topic format
                if not topic.startswith("projection."):
                    all_valid = False
                    self.print_test_result(
                        f"  Topic format for {topic}", False,
                        "Should start with 'projection.'"
                    )
                    continue
                    
                # Check required fields
                required_fields = {
                    'camera_id': str,
                    'track_id': (int, float),
                    'global_id': (int, float),
                    'world_x': (int, float),
                    'world_y': (int, float),
                    'timestamp': (int, float),
                    'confidence': (int, float)
                }
                
                for field, expected_type in required_fields.items():
                    if field not in data:
                        all_valid = False
                        self.print_test_result(
                            f"  Field '{field}' in {data.get('camera_id', 'unknown')}", 
                            False, "Missing"
                        )
                    elif not isinstance(data[field], expected_type):
                        all_valid = False
                        self.print_test_result(
                            f"  Field '{field}' type in {data.get('camera_id', 'unknown')}", 
                            False, f"Expected {expected_type}, got {type(data[field])}"
                        )
                        
            if all_valid and len(projections) == len(cameras):
                self.test_results['output_format_test'] = True
                self.print_test_result(
                    "Output Message Format", True,
                    f"All {len(projections)} messages have correct format"
                )
            else:
                self.print_test_result(
                    "Output Message Format", False,
                    f"Format issues found or missing messages ({len(projections)}/{len(cameras)})"
                )
                
        finally:
            pub_socket.close()
            sub_socket.close()
            
        return self.test_results['output_format_test']
        
    def test_error_handling(self) -> bool:
        """Test error handling and logging."""
        self.print_header("Testing Error Handling")
        
        pub_socket = self.context.socket(zmq.PUB)
        pub_socket.connect("ipc:///tmp/mall_frontend.zmq")
        
        sub_socket = self.context.socket(zmq.SUB)
        sub_socket.connect("ipc:///tmp/mall_backend.zmq")
        sub_socket.setsockopt_string(zmq.SUBSCRIBE, "projection")
        
        time.sleep(1)
        
        try:
            # Test various error conditions
            error_cases = [
                {
                    'name': 'Invalid msgpack data',
                    'topic': 'reid.HallWide',
                    'data': b'invalid msgpack data'
                },
                {
                    'name': 'Empty message',
                    'topic': 'reid.PC',
                    'data': msgpack.packb({}, use_bin_type=True)
                },
                {
                    'name': 'Unknown camera',
                    'topic': 'reid.UnknownCamera',
                    'data': msgpack.packb(self.create_test_reid_message("UnknownCamera"), 
                                        use_bin_type=True)
                }
            ]
            
            errors_handled = True
            for case in error_cases:
                logger.info(f"Testing error case: {case['name']}")
                
                try:
                    pub_socket.send_multipart([
                        case['topic'].encode('utf-8'),
                        case['data']
                    ])
                    
                    # The module should handle errors gracefully
                    # We shouldn't receive invalid projections
                    if sub_socket.poll(1000):
                        parts = sub_socket.recv_multipart()
                        # If we receive a message for an error case, 
                        # check if it's properly formatted
                        if case['name'] == 'Unknown camera':
                            # This might still produce a projection with default homography
                            logger.info("Received projection for unknown camera (might use default)")
                        else:
                            errors_handled = False
                            self.print_test_result(
                                f"  {case['name']}", False,
                                "Should not produce projection for invalid input"
                            )
                    else:
                        self.print_test_result(
                            f"  {case['name']}", True,
                            "Error handled gracefully (no invalid output)"
                        )
                        
                except Exception as e:
                    errors_handled = False
                    self.print_test_result(
                        f"  {case['name']}", False,
                        f"Exception during test: {e}"
                    )
                    
            self.test_results['error_handling_test'] = errors_handled
            
            # Also send a valid message to ensure module is still working
            valid_message = self.create_test_reid_message("HallWide", 99)
            pub_socket.send_multipart([
                b"reid.HallWide",
                msgpack.packb(valid_message, use_bin_type=True)
            ])
            
            if sub_socket.poll(2000):
                self.print_test_result(
                    "Recovery after errors", True,
                    "Module continues working after error cases"
                )
            else:
                self.test_results['error_handling_test'] = False
                self.print_test_result(
                    "Recovery after errors", False,
                    "Module stopped responding after error cases"
                )
                
        finally:
            pub_socket.close()
            sub_socket.close()
            
        return self.test_results['error_handling_test']
        
    def run_all_tests(self):
        """Run all tests and display results."""
        self.print_header("CALIB MODULE REFACTORING TEST SUITE")
        
        print(f"{Fore.YELLOW}Prerequisites:{Style.RESET_ALL}")
        print("1. ZMQ proxy must be running")
        print("2. Calib module must be running")
        print("3. No other modules should be publishing reid.* messages\n")
        
        print("Starting tests automatically...")
        
        # Run tests in sequence
        tests = [
            ('subscription', self.test_subscription),
            ('message_format', self.test_message_format_handling),
            ('projection', self.test_coordinate_projection),
            ('output_format', self.test_output_message_format),
            ('error_handling', self.test_error_handling)
        ]
        
        for test_name, test_func in tests:
            try:
                test_func()
            except Exception as e:
                logger.error(f"Test {test_name} failed with exception: {e}")
                self.test_results[f'{test_name}_test'] = False
                
            time.sleep(1)  # Brief pause between tests
            
        # Display summary
        self.print_header("TEST SUMMARY")
        
        total_tests = len(self.test_results)
        passed_tests = sum(1 for passed in self.test_results.values() if passed)
        
        print(f"Total Tests: {total_tests}")
        print(f"Passed: {Fore.GREEN}{passed_tests}{Style.RESET_ALL}")
        print(f"Failed: {Fore.RED}{total_tests - passed_tests}{Style.RESET_ALL}\n")
        
        for test_name, passed in self.test_results.items():
            self.print_test_result(test_name.replace('_', ' ').title(), passed)
            
        if passed_tests == total_tests:
            print(f"\n{Fore.GREEN}✓ ALL TESTS PASSED! Calib module refactoring is working correctly.{Style.RESET_ALL}")
        else:
            print(f"\n{Fore.RED}✗ Some tests failed. Please check the calib module implementation.{Style.RESET_ALL}")
            
        return passed_tests == total_tests


def main():
    """Main entry point."""
    tester = CalibModuleTester()
    
    try:
        success = tester.run_all_tests()
        exit(0 if success else 1)
    except KeyboardInterrupt:
        print(f"\n{Fore.YELLOW}Tests interrupted by user.{Style.RESET_ALL}")
        exit(2)
    except Exception as e:
        print(f"\n{Fore.RED}Unexpected error: {e}{Style.RESET_ALL}")
        logger.exception("Test suite failed")
        exit(3)


if __name__ == "__main__":
    main()