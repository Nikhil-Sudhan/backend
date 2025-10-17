from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import uvicorn
import json
import os
import sys

# Add the backend directory to Python path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

# If vendored dependencies exist, add them to sys.path so system Python can import them
vendor_dir = os.path.join(current_dir, 'vendor')
if os.path.isdir(vendor_dir):
    sys.path.insert(0, vendor_dir)

# Import the OpenAI assistant
from src.auto.openai_assistant import get_and_execute_drone_commands
from src.auto.function import check_heartbeat, set_mode, arm_disarm, takeoff, condition_yaw, change_speed, move_local_ned, move_global_int
from src.auto.cpp_function import generate_cross_coverage_path
try:
    from pymavlink import mavutil
except Exception as e:
    mavutil = None
    print(f"Warning: pymavlink not available ({e}). MAVLink endpoints will be disabled.")

app = FastAPI(title="Pluto UAV Command API")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

class CommandRequest(BaseModel):
    command: str
    waypoint_file: Optional[str] = None  # Optional waypoint file for cross coverage
    drone_name: Optional[str] = None
    home_base: Optional[Dict[str, Any]] = None

class Waypoint(BaseModel):
    lat: float
    lon: float
    alt: float

class Mission(BaseModel):
    waypoints_name: str
    waypoints: List[Waypoint]

class CommandWithWaypointsRequest(BaseModel):
    command: str
    waypoints: List[Dict[str, Any]]
    drone_name: Optional[str] = None
    home_base: Optional[Dict[str, Any]] = None

class CrossCoverageRequest(BaseModel):
    json_file: str
    altitude: float = 50
    line_spacing_in_meter: float = 20
    smooth_path_edges: bool = True
    smooth_path_edge_intensity: int = 50

class RealtimeCrossCoverageRequest(BaseModel):
    waypoints_data: List[Dict[str, Any]]
    altitude: float = 50
    line_spacing_in_meter: float = 20
    smooth_path_edges: bool = True
    smooth_path_edge_intensity: int = 50

@app.get("/")
async def root():
    return {"message": "UAV Command API is running"}

@app.post("/execute-command")
async def execute_command(request: CommandRequest):
    """Process command through OpenAI and execute on drone in Gazebo"""
    print(f"Received command: {request.command}")
    print(f"Waypoint file: {request.waypoint_file}")
    
    try:
        # Enforce drone name presence
        if not request.drone_name:
            return {
                "message": "Please mention the drone name using @<drone> in the prompt.",
                "status": "failed",
                "error": "missing_drone_name"
            }

        # Send command to OpenAI assistant with context and return strict mission JSON
        success, function_list, waypoint_data = get_and_execute_drone_commands(
            request.command,
            waypoints_data=None,
            drone_name=request.drone_name,
            home_base=request.home_base
        )
        
        if success:
            response_data = {
                "message": f"Command executed successfully: {request.command}",
                "status": "success",
                "executed_functions": function_list,
                "drone_name": request.drone_name,
                "home_base": request.home_base
            }
            
            # Add waypoint data if generated
            if waypoint_data:
                response_data["waypoint_data"] = waypoint_data
                # Convenience: also expose mission at top-level for frontend
                try:
                    mission_obj = waypoint_data.get("mission") if isinstance(waypoint_data, dict) else None
                    if mission_obj:
                        response_data["mission"] = mission_obj
                except Exception:
                    pass
                response_data["message"] += " - Waypoint data generated for frontend visualization"
            
            return response_data
        else:
            return {
                "message": f"Command failed: {request.command}",
                "status": "failed",
                "executed_functions": function_list if 'function_list' in locals() else []
            }
            
    except Exception as e:
        print(f"Error processing command: {str(e)}")
        return {
            "message": f"Error processing command: {request.command}",
            "status": "error",
            "error": str(e)
        }

@app.post("/execute-command-with-waypoints")
async def execute_command_with_waypoints(request: CommandWithWaypointsRequest):
    """Process command with waypoint data for cross coverage path generation"""
    print(f"Received command: {request.command}")
    print(f"Received waypoints: {request.waypoints}")
    
    try:
        # Enforce drone name presence
        if not request.drone_name:
            return {
                "message": "Please mention the drone name using @<drone> in the prompt.",
                "status": "failed",
                "error": "missing_drone_name"
            }

        # Send command to OpenAI assistant for processing and execution with context
        # The OpenAI assistant will detect cross coverage commands and call the generate_cross_coverage_path function
        success, function_list, waypoint_data = get_and_execute_drone_commands(
            request.command,
            request.waypoints,
            drone_name=request.drone_name,
            home_base=request.home_base
        )
        
        if success:
            # Check if cross coverage path was generated
            cross_coverage_result = None
            for func_name, result in function_list:
                if func_name == "generate_cross_coverage_path" and result is not None and result != -1:
                    cross_coverage_result = result
                    break
            
            response_data = {
                "message": f"Command processed successfully: {request.command}",
                "status": "success",
                "command": request.command,
                "waypoints": request.waypoints,
                "executed_functions": function_list
            }
            
            # Add cross coverage path data if generated and persist to file
            if cross_coverage_result:
                response_data["cross_coverage_path"] = cross_coverage_result
                try:
                    import os, json
                    os.makedirs("cache", exist_ok=True)
                    with open(os.path.join("cache", "cpp_path.json"), "w") as f:
                        json.dump(cross_coverage_result, f, indent=2)
                except Exception as e:
                    print(f"Failed to write cpp_path.json: {e}")
            
            # Add waypoint data if generated
            if waypoint_data:
                response_data["waypoint_data"] = waypoint_data
                # Convenience: also expose mission at top-level for frontend
                try:
                    mission_obj = waypoint_data.get("mission") if isinstance(waypoint_data, dict) else None
                    if mission_obj:
                        response_data["mission"] = mission_obj
                except Exception:
                    pass
                response_data["message"] += " - Waypoint data generated for frontend visualization"
            
            return response_data
        else:
            return {
                "message": f"Command failed: {request.command}",
                "status": "failed",
                "command": request.command,
                "waypoints": request.waypoints,
                "executed_functions": function_list if 'function_list' in locals() else []
            }
            
    except Exception as e:
        print(f"Error processing command with waypoints: {str(e)}")
        return {
            "message": f"Error processing command with waypoints",
            "status": "error",
            "error": str(e)
        }

@app.post("/generate-cross-coverage-realtime")
async def generate_cross_coverage_realtime(request: RealtimeCrossCoverageRequest):
    """Generate cross coverage path in real-time based on parameters"""
    try:
        print(f"Generating real-time cross coverage path:")
        print(f"  - Altitude: {request.altitude}")
        print(f"  - Line spacing: {request.line_spacing_in_meter}")
        print(f"  - Smooth edges: {request.smooth_path_edges}")
        print(f"  - Smooth intensity: {request.smooth_path_edge_intensity}")
        print(f"  - Waypoints data length: {len(request.waypoints_data)}")
        
        # Call the cross coverage generation function directly
        cross_coverage_result = generate_cross_coverage_path(
            waypoints_data=request.waypoints_data,
            altitude=request.altitude,
            line_spacing_in_meter=request.line_spacing_in_meter,
            smooth_path_edges=request.smooth_path_edges,
            smooth_path_edge_intensity=request.smooth_path_edge_intensity
        )
        
        if cross_coverage_result is None:
            return {
                "status": "error",
                "message": "Failed to generate cross coverage path. Check waypoint data."
            }
        
        # Cache the result for potential future use
        try:
            import os, json
            os.makedirs("cache", exist_ok=True)
            with open(os.path.join("cache", "realtime_cpp_path.json"), "w") as f:
                json.dump(cross_coverage_result, f, indent=2)
        except Exception as e:
            print(f"Failed to cache realtime cross coverage path: {e}")
        
        return {
            "status": "success",
            "message": "Cross coverage path generated successfully",
            "cross_coverage_path": cross_coverage_result,
            "parameters": {
                "altitude": request.altitude,
                "line_spacing_in_meter": request.line_spacing_in_meter,
                "smooth_path_edges": request.smooth_path_edges,
                "smooth_path_edge_intensity": request.smooth_path_edge_intensity
            }
        }
        
    except Exception as e:
        print(f"Error generating real-time cross coverage path: {str(e)}")
        return {
            "status": "error",
            "message": f"Error generating cross coverage path: {str(e)}",
            "error": str(e)
        }

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

# =============================
# MAVLink execution endpoints
# =============================

class MavlinkCommand(BaseModel):
    function: str
    args: Dict[str, Any] = {}

class MavlinkSequenceRequest(BaseModel):
    commands: List[MavlinkCommand]

@app.post("/mavlink/execute-sequence")
async def mavlink_execute_sequence(request: MavlinkSequenceRequest):
    try:
        if mavutil is None:
            return {"status": "error", "error": "pymavlink_unavailable"}
        # Connect to vehicle
        master = mavutil.mavlink_connection('udp:127.0.0.1:14550', source_system=255)
        check_heartbeat(master, timeout_s=5.0)

        # Map of function names to implementations
        function_map = {
            "set_mode": set_mode,
            "arm_disarm": arm_disarm,
            "takeoff": takeoff,
            "condition_yaw": condition_yaw,
            "change_speed": change_speed,
            "move_local_ned": move_local_ned,
            "move_global_int": move_global_int,
        }

        results = []
        for cmd in request.commands:
            func = function_map.get(cmd.function)
            if not func:
                results.append({"function": cmd.function, "result": "unknown_function"})
                continue
            try:
                res = func(master, **(cmd.args or {}))
                results.append({"function": cmd.function, "result": res})
            except Exception as e:
                results.append({"function": cmd.function, "result": f"error: {e}"})

        return {"status": "success", "results": results}
    except Exception as e:
        return {"status": "error", "error": str(e)}

@app.post("/waypoints")
def save_mission(mission: Mission):
    """Save mission waypoints to JSON file"""
    # Create missions directory if it doesn't exist
    os.makedirs("missions", exist_ok=True)
    
    with open(f"missions/{mission.waypoints_name}.json", "w") as f:
        json.dump(mission.dict(), f, indent=4)
    
    print(f"Mission saved: {mission.waypoints_name}")
    return {"status": "saved", "mission": mission.waypoints_name}

if __name__ == "__main__":
    # Bind to loopback to avoid firewall prompts and ensure EXE can reach backend reliably
    port = int(os.environ.get("PORT", 8000))

    uvicorn.run(app, host="0.0.0.0", port=port)