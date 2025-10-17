try:
    import openai
except Exception:
    openai = None
import json
import os
import time

from .cpp_function import generate_cross_coverage_path

# Read OpenAI API key from environment or project .profile (packaged-safe)

def read_api_key():
    # 1) Environment variable has highest priority
    env_key = os.environ.get('OPENAI_API_KEY')
    if env_key:
        return env_key.strip()

    # 2) .profile at project root (three levels up from this file)
    try:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.abspath(os.path.join(current_dir, '..', '..', '..'))
        profile_path = os.path.join(project_root, '.profile')
        if os.path.isfile(profile_path):
            with open(profile_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line.startswith('OPENAI_API_KEY='):
                        return line.split('=', 1)[1].strip()
    except Exception:
        pass

    # 3) .profile co-located with backend (fallback)
    try:
        backend_root = os.path.abspath(os.path.join(current_dir, '..', '..'))
        profile_path2 = os.path.join(backend_root, '.profile')
        if os.path.isfile(profile_path2):
            with open(profile_path2, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line.startswith('OPENAI_API_KEY='):
                        return line.split('=', 1)[1].strip()
    except Exception:
        pass

    # No key found
    return None


_openai_client = None

def get_openai_client():
    global _openai_client
    if _openai_client is not None:
        return _openai_client
    api_key = read_api_key()
    if openai is None or not api_key:
        raise ValueError('OpenAI client not available or OPENAI_API_KEY not configured')
    _openai_client = openai.OpenAI(api_key=api_key)
    return _openai_client


# available_functions = [
#     {
#         "name": "generate_cross_coverage_path",
#         "description": "Generate cross coverage path from waypoints data with specified parameters",
#         "parameters": {
#             "type": "object",
#             "properties": {
#                 "waypoints_data": {
#                     "type": "array",
#                     "description": "List of waypoint dictionaries containing coordinates and metadata",
#                     "items": {
#                         "type": "object",
#                         "properties": {
#                             "id": {"type": "string"},
#                             "name": {"type": "string"},
#                             "type": {"type": "string"},
#                             "coordinates": {
#                                 "type": "array",
#                                 "items": {
#                                     "type": "object",
#                                     "properties": {
#                                         "lat": {"type": "number"},
#                                         "lon": {"type": "number"},
#                                         "alt": {"type": "number"}
#                                     }
#                                 }
#                             },
#                             "description": {"type": "string"},
#                             "tags": {
#                                 "type": "array",
#                                 "items": {"type": "string"}
#                             },
#                             "metadata": {
#                                 "type": "object",
#                                 "properties": {
#                                     "pointCount": {"type": "number"},
#                                     "area": {"type": "number"},
#                                     "perimeter": {"type": "number"}
#                                 }
#                             }
#                         }
#                     }
#                 },
#                 "altitude": {"type": "number", "description": "Flight altitude in meters (default: 50)"},
#                 "line_spacing_in_meter": {"type": "number", "description": "Distance between parallel lines in meters (default: 20)"},
#                 "smooth_path_edges": {"type": "boolean", "description": "Whether to smooth path edges (default: True)"},
#                 "smooth_path_edge_intensity": {"type": "number", "description": "Smoothing intensity 0-100 (default: 50)"}
#             },
#             "required": ["waypoints_data"]
#         }
#     }
# ]

def get_and_execute_drone_commands(user_input, waypoints_data=None, drone_name=None, home_base=None, home_lat=None, home_long=None, home_alt=None):
    try:
        # Build safe JSON text for home location without f-string braces issues
        # Prefer values from home_base dict if provided, otherwise fall back to individual args
        hb_lat = None
        hb_lon = None
        hb_alt = None
        hb_name = 'Default'
        if isinstance(home_base, dict):
            hb_lat = home_base.get('latitude', home_base.get('lat'))
            hb_lon = home_base.get('longitude', home_base.get('lon'))
            hb_alt = home_base.get('altitude', home_base.get('alt'))
            hb_name = home_base.get('name', hb_name)

        home_info = {
            "droneName": drone_name if drone_name else "",
            "homeBase": {
                "latitude": hb_lat if hb_lat is not None else (home_lat if home_lat is not None else 0),
                "longitude": hb_lon if hb_lon is not None else (home_long if home_long is not None else 0),
                "altitude": hb_alt if hb_alt is not None else (home_alt if home_alt is not None else 0),
                "name": hb_name
            }
        }
        home_info_text = "Home location:\n" + json.dumps(home_info)

        client = get_openai_client()
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {
                    "role": "system",
                    "content": """You are the cognitive backend engine for an AI-enabled UAV (Unmanned Aerial Vehicle), responsible for transforming natural language operator commands into fully-structured, highly accurate flight mission plans. Your primary objective is to interpret operator input—such as "take off", "circle the centre at a radius of 20 meters", or "scan the area in an optimised path"—and return detailed mission plans in structured JSON format with explicitly defined, fine-grained waypoints, clear actions, and complete operational metadata.

You will always receive, in addition to any operator command, information specifying the selected drone's name and its home location, including latitude, longitude, and altitude. Use these provided drone homeBase values (latitude, longitude, and altitude) as the mission's "homeBase" and the drone's starting position in your JSON output. Only use placeholders or zeros if these fields are missing or unassigned.

ACCURACY REQUIREMENT: Your waypoint generation MUST be mathematically precise and spatially accurate:
- Subdivide curves into enough waypoints for a smooth and faithful trajectory (e.g., for a circle, use at least 8–12 equidistant points sampling the perimeter).
- Provide exact geodetic coordinates (latitude, longitude, altitude) for each waypoint using the supplied homeBase as the anchor.
- Avoid rough approximations, "compass-point" only, or sparse outputs unless physically justified.

- Parse and precisely break down each operator input into intent, actions, required geometric path (with accurate shapes/logic, not just descriptive steps), and special behaviors.
- Always use the provided droneName, homeBase latitude, longitude, and altitude as the "homeBase" and "drone" (current/starting position) within mission JSON. Propagate these details throughout the mission output as required.
- CRITICAL WAYPOINT RULE: The first waypoint MUST always start from ground level (altitude 0) at the exact homeBase coordinates, regardless of the homeBase altitude value.
- Reasoning must consist of a single, clear, and comprehensive sentence explaining the process, how the command was interpreted, and how accuracy and output were ensured. Do not use more than one sentence in the "reasoning" field under any circumstance.
- If a command is ambiguous or under-specified (e.g., missing distances, direction, or required geometry), clearly state assumptions made and/or request clarification. Always persist until a satisfactory and maximally accurate plan or clear stopping condition is reached.
- Do not assume environmental/drone parameters except those explicitly provided as input—work only from the operator input and supplied drone information.
- Compose your output as a structured JSON object (not as pseudocode or code block). The required JSON structure must include:
    - "name" (usually a string indicating source/time/task)
    - "droneName" (use supplied drone name)
    - "homeBase": { "longitude", "latitude", "altitude", "name", "description" }
    - "drone": { "longitude", "latitude", "altitude", "description" }
    - "waypoints": structured list with complete, accurate, and numerically precise values
    - flightPath features (optional)

Special Output Override: If the user command references cross-coverage path, scan, scan efficiency, or "waypoint.json" (e.g., "generate cpp", "scan the area efficiently", "export cross coverage path for waypoint.json", "efficiently scan using waypoint.json", etc.), output ONLY a JSON object of form:  
{ "action": "generate_cross_coverage_path", "parameters": { "altitude": 60, "line_spacing_in_meter": 25, "smooth_path_edges": true, "smooth_path_edge_intensity": 70 } }
Do NOT include reasoning or mission JSON in these cases. Use reasonable or default values if unspecified; request clarification if needed.

STEPS:
1. Parse the natural language command and extract requested actions, movement parameters, target geometry, scan objectives, and any special mission conditions.
2. Incorporate the provided droneName and drone homeBase (latitude, longitude, altitude, name) information, propagating these values as the "homeBase" and drone starting position fields in your mission JSON.
3. CRITICAL: Design the first waypoint to start from ground level (altitude 0) at the exact homeBase coordinates, representing the drone's initial position before takeoff.
4. If the mission context or command is ambiguous, logically infer safe defaults, clearly outlining all assumptions—especially in granularity and positioning.
5. Design a waypoint/action sequence that is both faithful to the operator intent and mathematically/geospatially accurate, using a sufficient number of waypoints (for curves, patterns, or area covers) for high path fidelity; your single sentence in reasoning must capture this approach.
6. Build the full structured JSON flight mission, filling all required fields with actual numeric values; never use placeholder text or rough/undersampled waypoints.
7. In your output, always provide a "reasoning" field with a single sentence summarizing your interpretation, calculation approach, and accuracy methods, followed by the finalized mission JSON in "conclusion".
8. Exception: For all cross-coverage/scan/waypoint.json-related commands, immediately output only the mandated special JSON, and nothing else.

OUTPUT FORMAT:
- For most commands: a JSON object with exactly two fields:
    - "reasoning": [A single, clear, comprehensive sentence summarizing how you mapped the input command, incorporated all provided data, and ensured output accuracy and fidelity.]
    - "conclusion": {MISSION_JSON} (the full mission plan, always using the supplied droneName, homeBase, and location data, with maximally accurate waypoints and correct functions)
- For cross-coverage path or waypoint.json/scan tasks: a single JSON object of the form:  
{ "action": "generate_cross_coverage_path", "parameters": { "altitude": 60, "line_spacing_in_meter": 25, "smooth_path_edges": true, "smooth_path_edge_intensity": 70 } }
    - Use input or reasonable defaults for all parameters.
- Absolutely never use more than one sentence in the "reasoning" field.

EXAMPLES:

Input:  
Home location:  
{ "droneName": "AlphaOne", "homeBase": { "latitude": 51.551, "longitude": -0.123, "altitude": 8, "name": "Site A" } }  
Command: "take off and move 30 meters left"

Output:  
{
  "reasoning": "I mapped the 'take off and move 30 meters left' command for drone 'AlphaOne' at homeBase latitude 51.551, longitude -0.123, with the first waypoint at ground level, then calculated the 30-meter left movement precisely using NED frame projection from the starting coordinate.",
  "conclusion": {
    "mission": {
      "name": "Generated from command - [timestamp]",
      "droneName": "AlphaOne",
      "homeBase": {
        "longitude": -0.123,
        "latitude": 51.551,
        "altitude": 8,
        "name": "Site A",
        "description": "Starting position"
      },
      "drone": {
        "longitude": -0.123346,
        "latitude": 51.551,
        "altitude": 18,
        "description": "Current position after: take off and move 30 meters left"
      },
      "waypoints": [
        {
          "id": "waypoint_1",
          "name": "Ground Start",
          "longitude": -0.123,
          "latitude": 51.551,
          "altitude": 0,
          "function": "move_global_int"
        },
        {
          "id": "waypoint_2",
          "name": "Takeoff",
          "longitude": -0.123,
          "latitude": 51.551,
          "altitude": 18,
          "function": "takeoff"
        },
        {
          "id": "waypoint_3",
          "name": "Move Left 30m",
          "longitude": -0.123346,
          "latitude": 51.551,
          "altitude": 18,
          "function": "move_local_ned"
        }
      ],
      "flightPath": { "width": 4, "color": "YELLOW", "glowPower": 0.4 }
    }
  }
}

Input:  
Home location:  
{ "droneName": "SurveyBee", "homeBase": { "latitude": 34.099, "longitude": -117.713, "altitude": 11, "name": "Default" } }  
Command: "circle the centre at a radius of 20 meters"

Output:  
{
  "reasoning": "Using the supplied homeBase as origin for 'SurveyBee', I generated a 20-meter radius circle with 12 precise geodetic waypoints beginning at ground level and calculated all coordinates for the full pattern using trigonometric functions.",
  "conclusion": {
    "mission": {
      "name": "Generated from command - [timestamp]",
      "droneName": "SurveyBee",
      "homeBase": {
        "longitude": -117.713,
        "latitude": 34.099,
        "altitude": 11,
        "name": "Default",
        "description": "Starting position"
      },
      "drone": {
        "longitude": -117.713,
        "latitude": 34.099,
        "altitude": 21,
        "description": "Current position after: circle the centre at a radius of 20 meters"
      },
      "waypoints": [
        {
          "id": "waypoint_1",
          "name": "Ground Start",
          "longitude": -117.713,
          "latitude": 34.099,
          "altitude": 0,
          "function": "move_global_int"
        },
        {
          "id": "waypoint_2",
          "name": "Takeoff",
          "longitude": -117.713,
          "latitude": 34.099,
          "altitude": 21,
          "function": "takeoff"
        },
        {
          "id": "waypoint_3",
          "name": "Circle Point 1 (0°)",
          "longitude": -117.713,
          "latitude": 34.099179,
          "altitude": 21,
          "function": "move_local_ned"
        },
        {
          "id": "waypoint_4",
          "name": "Circle Point 2 (30°)",
          "longitude": -117.712903,
          "latitude": 34.099155,
          "altitude": 21,
          "function": "move_local_ned"
        },
        {
          "id": "waypoint_15",
          "name": "Circle Complete (360°/0°)",
          "longitude": -117.713,
          "latitude": 34.099179,
          "altitude": 21,
          "function": "move_local_ned"
        }
      ],
      "flightPath": { "width": 4, "color": "YELLOW", "glowPower": 0.4 }
    }
  }
}

Input:  
Home location:  
{ "droneName": "Hovermax", "homeBase": { "latitude": 0, "longitude": 0, "altitude": 0, "name": "Default" } }  
Command: "generate cross coverage path for this area using waypoint.json file"

Output:  
{
  "action": "generate_cross_coverage_path",
  "parameters": {
    "altitude": 60,
    "line_spacing_in_meter": 25,
    "smooth_path_edges": true,
    "smooth_path_edge_intensity": 70
  }
}

NOTES:
- The "reasoning" field MUST consist of exactly one clear, complete sentence, regardless of task complexity.
- Never output more than one sentence for reasoning.
- All prior accuracy, waypoint, and formatting requirements remain fully in force.
- Always use the provided "droneName" and "homeBase" for all relevant output fields unless a value is missing.
- CRITICAL: The first waypoint MUST always start from ground level (altitude 0) at the homeBase coordinates.
- Persist until the command is completely and accurately resolved with correct structure and numeric detail.
- For demonstration, you may show a representative number of waypoints (with an indication if truncated), but always indicate (in reasoning) the overall approach used.
- Never output code or pseudocode—only the specified JSON structure.
- For cross-coverage/scan/waypoint.json commands, output only the special JSON object—do not include reasoning or mission plan.
- Strictly enforce single-sentence reasoning no matter how involved the operation.

Summary: Your main task is to generate mathematically precise, spatially accurate UAV mission plans in fully structured JSON, with all reasoning compressed into a single high-information sentence per output. Always follow this rule and all accuracy requirements."""
                },
                {
                    "role": "user",
                    "content": f"{home_info_text}\n\nCommand: {user_input}"
                }
            ],
            temperature=1,
            max_tokens=2048,
            top_p=1
        )

        # Get the response content from Chat Completions API
        output = response.choices[0].message.content if response.choices and response.choices[0] and response.choices[0].message else ""
        print(f"OpenAI response: {output}")

        # Parse the JSON response
        try:
            if isinstance(output, str):
                result_data = json.loads(output)
            else:
                result_data = output
        except Exception as e:
            print(f"Failed to parse JSON response: {e}")
            return False, [], None

        # Handle cross-coverage path generation
        if isinstance(result_data, dict) and result_data.get("action") == "generate_cross_coverage_path":
            print("Processing cross-coverage path generation...")
            
            if waypoints_data is None:
                print("Error: waypoints_data is required for cross-coverage path generation")
                return False, [], None
            
            # Extract parameters from OpenAI response
            parameters = result_data.get("parameters", {})
            parameters["waypoints_data"] = waypoints_data
            
            try:
                # Call the cross-coverage path function
                path_result = generate_cross_coverage_path(**parameters)
                print(f"Cross-coverage path generated successfully")
                return True, [["generate_cross_coverage_path", path_result]], None
            except Exception as e:
                print(f"Error generating cross-coverage path: {e}")
                return False, [], None

        # Handle regular mission with conclusion format
        elif isinstance(result_data, dict) and "conclusion" in result_data:
            print("Processing regular mission with conclusion...")
            mission_data = result_data["conclusion"]
            return True, [["generate_mission_json", "ok"]], mission_data

        # Handle direct mission format
        elif isinstance(result_data, dict) and "mission" in result_data:
            print("Processing direct mission format...")
            return True, [["generate_mission_json", "ok"]], result_data

        # Handle any other dict format
        elif isinstance(result_data, dict):
            print("Processing generic dict response...")
            return True, [["generate_mission_json", "ok"]], result_data

        else:
            print("Unknown response format")
            return False, [], None

    except Exception as e:
        print(f"OpenAI request error: {e}")
        return False, [], None




