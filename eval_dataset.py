"""Deterministic Automotive Engineering Evaluation Dataset (45 Questions & Ground Truth).

Strictly derived from the existing 4 source documents in IBD:
1. SAE_Automotive_Systems_Manual.md
2. Bosch_Chassis_and_Electrical_Guide.txt
3. ISO_26262_EV_Powertrain_Handbook.json
4. Four_Stroke_Spark_Ignition_Engine

Never ingested into IBD; kept strictly separate for evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any

SEED = 42
BASE_DIR = Path(__file__).resolve().parent

# 45 verified questions spanning all 6 domains, all 15 foundational intents
# (where supported by actual source facts), and multi-intent combinations.
_QA_SPEC: list[dict[str, Any]] = [
    # --- 1. ENGINE AND POWERTRAIN ---
    {
        "question_id": "Q01",
        "domain": "Engine and Powertrain",
        "question": "What is an Internal Combustion Engine?",
        "expected_intents": ["DEFINITION"],
        "is_multi_intent": False,
        "anchor_entity": "Internal Combustion Engine",
        "required_facts": ["Internal Combustion Engine is a Propulsion System."],
        "expected_relationships": [["Internal Combustion Engine", "is_a", "Propulsion System"]],
        "expected_nodes": ["Internal Combustion Engine", "Propulsion System"],
        "expected_answer_elements": ["propulsion system"],
        "supporting_sources": ["SAE_Automotive_Systems_Manual.md"],
    },
    {
        "question_id": "Q02",
        "domain": "Engine and Powertrain",
        "question": "What components does an Internal Combustion Engine consist of?",
        "expected_intents": ["COMPOSITION"],
        "is_multi_intent": False,
        "anchor_entity": "Internal Combustion Engine",
        "required_facts": [
            "Internal Combustion Engine consists of Engine Block, Cylinder Head, Pistons, Crankshaft, Camshaft, and Fuel Injectors."
        ],
        "expected_relationships": [
            ["Internal Combustion Engine", "consists_of", "Engine Block"],
            ["Internal Combustion Engine", "consists_of", "Cylinder Head"],
            ["Internal Combustion Engine", "consists_of", "Pistons"],
            ["Internal Combustion Engine", "consists_of", "Crankshaft"],
            ["Internal Combustion Engine", "consists_of", "Camshaft"],
            ["Internal Combustion Engine", "consists_of", "Fuel Injectors"],
        ],
        "expected_nodes": ["Internal Combustion Engine", "Engine Block", "Cylinder Head", "Pistons", "Crankshaft", "Camshaft", "Fuel Injectors"],
        "expected_answer_elements": ["engine block", "cylinder head", "piston", "crankshaft", "camshaft", "fuel injector"],
        "supporting_sources": ["SAE_Automotive_Systems_Manual.md"],
    },
    {
        "question_id": "Q03",
        "domain": "Engine and Powertrain",
        "question": "What is the function of a Crankshaft?",
        "expected_intents": ["FUNCTION"],
        "is_multi_intent": False,
        "anchor_entity": "Crankshaft",
        "required_facts": [
            "Crankshaft converts reciprocating motion into rotational motion.",
            "Crankshaft transfers rotational torque to Transmission.",
        ],
        "expected_relationships": [
            ["Crankshaft", "performs", "reciprocating motion to rotational motion conversion"],
            ["Crankshaft", "transfers_to", "Transmission"],
        ],
        "expected_nodes": ["Crankshaft", "reciprocating motion to rotational motion conversion", "Transmission"],
        "expected_answer_elements": ["reciprocating", "rotational", "transmission"],
        "supporting_sources": ["Four_Stroke_Spark_Ignition_Engine", "SAE_Automotive_Systems_Manual.md"],
    },
    {
        "question_id": "Q04",
        "domain": "Engine and Powertrain",
        "question": "What does a Turbocharger compress and what effect does it have on engine volumetric efficiency?",
        "expected_intents": ["FUNCTION", "EFFECT"],
        "is_multi_intent": True,
        "anchor_entity": "Turbocharger",
        "required_facts": [
            "Turbocharger compresses Intake Air.",
            "Turbocharger increases Engine Volumetric Efficiency.",
        ],
        "expected_relationships": [
            ["Turbocharger", "compresses", "Intake Air"],
            ["Turbocharger", "increases", "Engine Volumetric Efficiency"],
        ],
        "expected_nodes": ["Turbocharger", "Intake Air", "Engine Volumetric Efficiency"],
        "expected_answer_elements": ["intake air", "increases", "volumetric efficiency"],
        "supporting_sources": ["SAE_Automotive_Systems_Manual.md"],
    },
    {
        "question_id": "Q05",
        "domain": "Engine and Powertrain",
        "question": "What causes Engine Knock?",
        "expected_intents": ["CAUSE"],
        "is_multi_intent": False,
        "anchor_entity": "Engine Knock",
        "required_facts": [
            "Engine Knock is caused by Pre-ignition, Low Octane Fuel, or Excessive Cylinder Temperature."
        ],
        "expected_relationships": [
            ["Engine Knock", "caused_by", "Pre-ignition"],
            ["Engine Knock", "caused_by", "Low Octane Fuel"],
            ["Engine Knock", "caused_by", "Excessive Cylinder Temperature"],
        ],
        "expected_nodes": ["Engine Knock", "Pre-ignition", "Low Octane Fuel", "Excessive Cylinder Temperature"],
        "expected_answer_elements": ["pre-ignition", "low octane fuel", "excessive cylinder temperature"],
        "supporting_sources": ["SAE_Automotive_Systems_Manual.md"],
    },
    {
        "question_id": "Q06",
        "domain": "Engine and Powertrain",
        "question": "At what RPM range does an Internal Combustion Engine typically operate?",
        "expected_intents": ["QUANTITY"],
        "is_multi_intent": False,
        "anchor_entity": "Internal Combustion Engine",
        "required_facts": ["Internal Combustion Engine typically operates at 800 to 6500 rpm."],
        "expected_relationships": [
            ["Internal Combustion Engine", "has_value", "800 to 6500 rpm"],
            ["800 to 6500 rpm", "has_unit", "rpm"],
        ],
        "expected_nodes": ["Internal Combustion Engine", "800 to 6500 rpm", "rpm"],
        "expected_answer_elements": ["800", "6500", "rpm"],
        "supporting_sources": ["SAE_Automotive_Systems_Manual.md"],
    },
    {
        "question_id": "Q07",
        "domain": "Engine and Powertrain",
        "question": "How does a connecting rod relate to the pistons and crankshaft?",
        "expected_intents": ["RELATIONSHIP"],
        "is_multi_intent": False,
        "anchor_entity": "connecting rod",
        "required_facts": [
            "The connecting rod transfers the force from the piston to the crankshaft."
        ],
        "expected_relationships": [
            ["Pistons", "transfers_to", "connecting rod"],
            ["connecting rod", "transfers_to", "Crankshaft"],
        ],
        "expected_nodes": ["connecting rod", "Pistons", "Crankshaft"],
        "expected_answer_elements": ["piston", "crankshaft", "force"],
        "supporting_sources": ["Four_Stroke_Spark_Ignition_Engine"],
    },
    {
        "question_id": "Q08",
        "domain": "Engine and Powertrain",
        "question": "What are the sequential stages of a four-stroke spark-ignition engine?",
        "expected_intents": ["PROCESS"],
        "is_multi_intent": False,
        "anchor_entity": "four-stroke spark-ignition engine",
        "required_facts": [
            "A four-stroke spark-ignition engine operates through four stages: intake, compression, power and exhaust."
        ],
        "expected_relationships": [
            ["intake stage", "precedes", "compression stage"],
            ["compression stage", "precedes", "power stage"],
            ["power stage", "precedes", "exhaust stage"],
        ],
        "expected_nodes": ["four-stroke spark-ignition engine", "intake stage", "compression stage", "power stage", "exhaust stage"],
        "expected_answer_elements": ["intake", "compression", "power", "exhaust"],
        "supporting_sources": ["Four_Stroke_Spark_Ignition_Engine"],
    },
    {
        "question_id": "Q09",
        "domain": "Engine and Powertrain",
        "question": "What controls the opening and closing of engine valves?",
        "expected_intents": ["FUNCTION"],
        "is_multi_intent": False,
        "anchor_entity": "engine valves",
        "required_facts": ["The camshaft controls the opening and closing of the engine valves."],
        "expected_relationships": [["Camshaft", "regulates", "engine valves"]],
        "expected_nodes": ["Camshaft", "engine valves"],
        "expected_answer_elements": ["camshaft"],
        "supporting_sources": ["Four_Stroke_Spark_Ignition_Engine"],
    },
    {
        "question_id": "Q10",
        "domain": "Engine and Powertrain",
        "question": "How is chemical energy transformed in the Combustion Chamber and where is fuel delivered?",
        "expected_intents": ["PROCESS", "RELATIONSHIP"],
        "is_multi_intent": True,
        "anchor_entity": "Combustion Chamber",
        "required_facts": [
            "Fuel Injector delivers atomized fuel to Combustion Chamber.",
            "Combustion Chamber transforms Chemical Energy into Mechanical Torque.",
        ],
        "expected_relationships": [
            ["Fuel Injectors", "transfers_to", "Combustion Chamber"],
            ["Chemical Energy", "transforms_into", "Mechanical Torque"],
        ],
        "expected_nodes": ["Combustion Chamber", "Fuel Injectors", "Chemical Energy", "Mechanical Torque"],
        "expected_answer_elements": ["fuel injector", "chemical energy", "mechanical torque"],
        "supporting_sources": ["SAE_Automotive_Systems_Manual.md"],
    },
    {
        "question_id": "Q11",
        "domain": "Engine and Powertrain",
        "question": "What happens to the air-fuel mixture during compression and ignition in the cylinder?",
        "expected_intents": ["PROCESS", "CAUSE"],
        "is_multi_intent": True,
        "anchor_entity": "Air-Fuel Mixture",
        "required_facts": [
            "Pistons compress the air-fuel mixture during compression.",
            "Spark plug and Ignition Coil ignite Air-Fuel Mixture.",
        ],
        "expected_relationships": [
            ["Pistons", "compresses", "Air-Fuel Mixture"],
            ["spark plug", "causes", "Air-Fuel Mixture"],
            ["Ignition Coil", "ignites", "Air-Fuel Mixture"],
        ],
        "expected_nodes": ["Air-Fuel Mixture", "Pistons", "spark plug", "Ignition Coil"],
        "expected_answer_elements": ["piston", "compress", "spark plug", "ignit"],
        "supporting_sources": ["Four_Stroke_Spark_Ignition_Engine", "SAE_Automotive_Systems_Manual.md"],
    },
    {
        "question_id": "Q12",
        "domain": "Engine and Powertrain",
        "question": "How does torque flow from the Transmission to the Drive Wheels?",
        "expected_intents": ["RELATIONSHIP", "PROCESS"],
        "is_multi_intent": True,
        "anchor_entity": "Transmission",
        "required_facts": [
            "Transmission is connected to Differential.",
            "Differential transfers Drive Torque to Drive Wheels.",
        ],
        "expected_relationships": [
            ["Transmission", "connected_to", "Differential"],
            ["Differential", "transfers_to", "Drive Wheels"],
        ],
        "expected_nodes": ["Transmission", "Differential", "Drive Wheels"],
        "expected_answer_elements": ["differential", "drive wheels"],
        "supporting_sources": ["SAE_Automotive_Systems_Manual.md"],
    },

    # --- 2. COOLING AND LUBRICATION ---
    {
        "question_id": "Q13",
        "domain": "Cooling and Lubrication",
        "question": "What components does the Cooling System consist of?",
        "expected_intents": ["COMPOSITION"],
        "is_multi_intent": False,
        "anchor_entity": "Cooling System",
        "required_facts": [
            "Cooling System consists of Radiator, Water Pump, Thermostat, Cooling Fan, and Engine Coolant."
        ],
        "expected_relationships": [
            ["Cooling System", "consists_of", "Radiator"],
            ["Cooling System", "consists_of", "Water Pump"],
            ["Cooling System", "consists_of", "Thermostat"],
            ["Cooling System", "consists_of", "Cooling Fan"],
            ["Cooling System", "consists_of", "Engine Coolant"],
        ],
        "expected_nodes": ["Cooling System", "Radiator", "Water Pump", "Thermostat", "Cooling Fan", "Engine Coolant"],
        "expected_answer_elements": ["radiator", "water pump", "thermostat", "cooling fan", "engine coolant"],
        "supporting_sources": ["SAE_Automotive_Systems_Manual.md"],
    },
    {
        "question_id": "Q14",
        "domain": "Cooling and Lubrication",
        "question": "Where is the Radiator mounted?",
        "expected_intents": ["LOCATION"],
        "is_multi_intent": False,
        "anchor_entity": "Radiator",
        "required_facts": ["Radiator is mounted in Front Engine Bay."],
        "expected_relationships": [["Radiator", "located_in", "Front Engine Bay"]],
        "expected_nodes": ["Radiator", "Front Engine Bay"],
        "expected_answer_elements": ["front engine bay"],
        "supporting_sources": ["SAE_Automotive_Systems_Manual.md"],
    },
    {
        "question_id": "Q15",
        "domain": "Cooling and Lubrication",
        "question": "What components does Engine Coolant cool?",
        "expected_intents": ["FUNCTION"],
        "is_multi_intent": False,
        "anchor_entity": "Engine Coolant",
        "required_facts": ["Engine Coolant cools Engine Block and Cylinder Head."],
        "expected_relationships": [
            ["Engine Coolant", "cools", "Engine Block"],
            ["Engine Coolant", "cools", "Cylinder Head"],
        ],
        "expected_nodes": ["Engine Coolant", "Engine Block", "Cylinder Head"],
        "expected_answer_elements": ["engine block", "cylinder head"],
        "supporting_sources": ["SAE_Automotive_Systems_Manual.md"],
    },
    {
        "question_id": "Q16",
        "domain": "Cooling and Lubrication",
        "question": "What causes Engine Overheating?",
        "expected_intents": ["CAUSE"],
        "is_multi_intent": False,
        "anchor_entity": "Engine Overheating",
        "required_facts": [
            "Engine Overheating is caused by Coolant Leak, Thermostat Failure, or Faulty Water Pump."
        ],
        "expected_relationships": [
            ["Engine Overheating", "caused_by", "Coolant Leak"],
            ["Engine Overheating", "caused_by", "Thermostat Failure"],
            ["Engine Overheating", "caused_by", "Faulty Water Pump"],
        ],
        "expected_nodes": ["Engine Overheating", "Coolant Leak", "Thermostat Failure", "Faulty Water Pump"],
        "expected_answer_elements": ["coolant leak", "thermostat failure", "water pump"],
        "supporting_sources": ["SAE_Automotive_Systems_Manual.md"],
    },
    {
        "question_id": "Q17",
        "domain": "Cooling and Lubrication",
        "question": "What is the operating temperature of Engine Coolant and what regulates coolant flow?",
        "expected_intents": ["QUANTITY", "FUNCTION"],
        "is_multi_intent": True,
        "anchor_entity": "Engine Coolant",
        "required_facts": [
            "Engine Coolant typically operates at 88 to 105 degC.",
            "Thermostat regulates Coolant Flow.",
        ],
        "expected_relationships": [
            ["Engine Coolant", "has_value", "88 to 105 degC"],
            ["Thermostat", "regulates", "Coolant Flow"],
        ],
        "expected_nodes": ["Engine Coolant", "88 to 105 degC", "Thermostat", "Coolant Flow"],
        "expected_answer_elements": ["88", "105", "thermostat"],
        "supporting_sources": ["SAE_Automotive_Systems_Manual.md"],
    },
    {
        "question_id": "Q18",
        "domain": "Cooling and Lubrication",
        "question": "What does the Water Pump do to Engine Coolant and what does the Cooling Fan increase?",
        "expected_intents": ["FUNCTION", "EFFECT"],
        "is_multi_intent": True,
        "anchor_entity": "Water Pump",
        "required_facts": [
            "Water Pump pressurizes Engine Coolant.",
            "Water Pump circulates Engine Coolant to Engine Block.",
            "Cooling Fan increases Airflow across Radiator.",
        ],
        "expected_relationships": [
            ["Water Pump", "pressurizes", "Engine Coolant"],
            ["Water Pump", "circulates", "Engine Coolant to Engine Block"],
            ["Cooling Fan", "increases", "Airflow across Radiator"],
        ],
        "expected_nodes": ["Water Pump", "Engine Coolant", "Cooling Fan", "Airflow across Radiator"],
        "expected_answer_elements": ["pressurize", "circulate", "airflow"],
        "supporting_sources": ["SAE_Automotive_Systems_Manual.md"],
    },
    {
        "question_id": "Q19",
        "domain": "Cooling and Lubrication",
        "question": "What components are in the Lubrication System?",
        "expected_intents": ["COMPOSITION"],
        "is_multi_intent": False,
        "anchor_entity": "Lubrication System",
        "required_facts": [
            "Lubrication System consists of Oil Pump, Oil Filter, Oil Sump, and Engine Oil."
        ],
        "expected_relationships": [
            ["Lubrication System", "consists_of", "Oil Pump"],
            ["Lubrication System", "consists_of", "Oil Filter"],
            ["Lubrication System", "consists_of", "Oil Sump"],
            ["Lubrication System", "consists_of", "Engine Oil"],
        ],
        "expected_nodes": ["Lubrication System", "Oil Pump", "Oil Filter", "Oil Sump", "Engine Oil"],
        "expected_answer_elements": ["oil pump", "oil filter", "oil sump", "engine oil"],
        "supporting_sources": ["SAE_Automotive_Systems_Manual.md"],
    },
    {
        "question_id": "Q20",
        "domain": "Cooling and Lubrication",
        "question": "What does Engine Oil lubricate and at what pressure does it operate?",
        "expected_intents": ["FUNCTION", "QUANTITY"],
        "is_multi_intent": True,
        "anchor_entity": "Engine Oil",
        "required_facts": [
            "Engine Oil lubricates Pistons, Crankshaft Bearings, and Camshaft.",
            "Engine Oil typically operates at 2.5 to 5.0 bar.",
        ],
        "expected_relationships": [
            ["Engine Oil", "lubricates", "Pistons"],
            ["Engine Oil", "lubricates", "Crankshaft Bearings"],
            ["Engine Oil", "lubricates", "Camshaft"],
            ["Engine Oil", "has_value", "2.5 to 5.0 bar"],
        ],
        "expected_nodes": ["Engine Oil", "Pistons", "Crankshaft Bearings", "Camshaft", "2.5 to 5.0 bar"],
        "expected_answer_elements": ["piston", "crankshaft bearings", "camshaft", "2.5", "5.0", "bar"],
        "supporting_sources": ["SAE_Automotive_Systems_Manual.md"],
    },

    # --- 3. BRAKING SYSTEMS ---
    {
        "question_id": "Q21",
        "domain": "Braking Systems",
        "question": "What components does the Hydraulic Braking System consist of?",
        "expected_intents": ["COMPOSITION"],
        "is_multi_intent": False,
        "anchor_entity": "Hydraulic Braking System",
        "required_facts": [
            "Hydraulic Braking System consists of Brake Pedal, Master Cylinder, Brake Lines, Brake Caliper, Brake Pads, and Brake Rotor."
        ],
        "expected_relationships": [
            ["Hydraulic Braking System", "consists_of", "Brake Pedal"],
            ["Hydraulic Braking System", "consists_of", "Master Cylinder"],
            ["Hydraulic Braking System", "consists_of", "Brake Lines"],
            ["Hydraulic Braking System", "consists_of", "Brake Caliper"],
            ["Hydraulic Braking System", "consists_of", "Brake Pads"],
            ["Hydraulic Braking System", "consists_of", "Brake Rotor"],
        ],
        "expected_nodes": ["Hydraulic Braking System", "Brake Pedal", "Master Cylinder", "Brake Lines", "Brake Caliper", "Brake Pads", "Brake Rotor"],
        "expected_answer_elements": ["brake pedal", "master cylinder", "brake lines", "brake caliper", "brake pads", "brake rotor"],
        "supporting_sources": ["SAE_Automotive_Systems_Manual.md"],
    },
    {
        "question_id": "Q22",
        "domain": "Braking Systems",
        "question": "How do the Master Cylinder, Brake Fluid, and Brake Caliper work together to actuate Brake Pads?",
        "expected_intents": ["PROCESS", "FUNCTION"],
        "is_multi_intent": True,
        "anchor_entity": "Master Cylinder",
        "required_facts": [
            "Master Cylinder pressurizes Brake Fluid.",
            "Brake Fluid actuates Brake Caliper.",
            "Brake Caliper actuates Brake Pads.",
        ],
        "expected_relationships": [
            ["Master Cylinder", "pressurizes", "Brake Fluid"],
            ["Brake Fluid", "actuates", "Brake Caliper"],
            ["Brake Caliper", "actuates", "Brake Pads"],
        ],
        "expected_nodes": ["Master Cylinder", "Brake Fluid", "Brake Caliper", "Brake Pads"],
        "expected_answer_elements": ["pressurize", "brake fluid", "brake caliper", "brake pads"],
        "supporting_sources": ["SAE_Automotive_Systems_Manual.md"],
    },
    {
        "question_id": "Q23",
        "domain": "Braking Systems",
        "question": "What energy transformation occurs at the Brake Pads and what causes Brake Fade?",
        "expected_intents": ["PROCESS", "CAUSE"],
        "is_multi_intent": True,
        "anchor_entity": "Brake Pads",
        "required_facts": [
            "Brake Pads transform Kinetic Energy into Thermal Energy.",
            "Brake Fade is caused by Overheated Brake Pads or Boiling Brake Fluid.",
        ],
        "expected_relationships": [
            ["Kinetic Energy", "transforms_into", "Thermal Energy"],
            ["Brake Fade", "caused_by", "Overheated Brake Pads"],
            ["Brake Fade", "caused_by", "Boiling Brake Fluid"],
        ],
        "expected_nodes": ["Brake Pads", "Kinetic Energy", "Thermal Energy", "Brake Fade", "Overheated Brake Pads", "Boiling Brake Fluid"],
        "expected_answer_elements": ["kinetic energy", "thermal energy", "overheated brake pads", "boiling brake fluid"],
        "supporting_sources": ["SAE_Automotive_Systems_Manual.md"],
    },
    {
        "question_id": "Q24",
        "domain": "Braking Systems",
        "question": "What category of system is the Anti-lock Braking System and what components does it consist of?",
        "expected_intents": ["CLASSIFICATION", "COMPOSITION"],
        "is_multi_intent": True,
        "anchor_entity": "Anti-lock Braking System",
        "required_facts": [
            "Anti-lock Braking System is a Safety Control System.",
            "Anti-lock Braking System consists of ABS Module, Wheel Speed Sensors, and Hydraulic Modulator.",
        ],
        "expected_relationships": [
            ["Anti-lock Braking System", "is_a", "Safety Control System"],
            ["Anti-lock Braking System", "consists_of", "ABS Module"],
            ["Anti-lock Braking System", "consists_of", "Wheel Speed Sensors"],
            ["Anti-lock Braking System", "consists_of", "Hydraulic Modulator"],
        ],
        "expected_nodes": ["Anti-lock Braking System", "Safety Control System", "ABS Module", "Wheel Speed Sensors", "Hydraulic Modulator"],
        "expected_answer_elements": ["safety control system", "abs module", "wheel speed sensor", "hydraulic modulator"],
        "supporting_sources": ["SAE_Automotive_Systems_Manual.md"],
    },
    {
        "question_id": "Q25",
        "domain": "Braking Systems",
        "question": "What does the ABS Module prevent, what sensors does it rely on, and what do those sensors monitor?",
        "expected_intents": ["PURPOSE", "RELATIONSHIP", "IDENTIFICATION"],
        "is_multi_intent": True,
        "anchor_entity": "ABS Module",
        "required_facts": [
            "ABS Module prevents Wheel Lockup.",
            "ABS Module relies on Wheel Speed Sensors.",
            "Wheel Speed Sensor monitors Wheel Rotational Speed.",
        ],
        "expected_relationships": [
            ["ABS Module", "prevents", "Wheel Lockup"],
            ["ABS Module", "requires", "Wheel Speed Sensors"],
            ["Wheel Speed Sensors", "monitors", "Wheel Rotational Speed"],
        ],
        "expected_nodes": ["ABS Module", "Wheel Lockup", "Wheel Speed Sensors", "Wheel Rotational Speed"],
        "expected_answer_elements": ["wheel lockup", "wheel speed sensor", "wheel rotational speed"],
        "supporting_sources": ["SAE_Automotive_Systems_Manual.md"],
    },
    {
        "question_id": "Q26",
        "domain": "Braking Systems",
        "question": "At what hydraulic pressure range does the Hydraulic Braking System typically operate?",
        "expected_intents": ["QUANTITY"],
        "is_multi_intent": False,
        "anchor_entity": "Hydraulic Braking System",
        "required_facts": ["Hydraulic Braking System typically operates at 80 to 120 bar."],
        "expected_relationships": [
            ["Hydraulic Braking System", "has_value", "80 to 120 bar"],
            ["80 to 120 bar", "has_unit", "bar"],
        ],
        "expected_nodes": ["Hydraulic Braking System", "80 to 120 bar", "bar"],
        "expected_answer_elements": ["80", "120", "bar"],
        "supporting_sources": ["SAE_Automotive_Systems_Manual.md"],
    },

    # --- 4. STEERING AND SUSPENSION ---
    {
        "question_id": "Q27",
        "domain": "Steering and Suspension",
        "question": "What parts does the Rack-and-Pinion Steering System consist of and where is it located?",
        "expected_intents": ["COMPOSITION", "LOCATION"],
        "is_multi_intent": True,
        "anchor_entity": "Rack-and-Pinion Steering System",
        "required_facts": [
            "Rack-and-Pinion Steering System consists of Steering Wheel, Steering Column, Steering Rack, Pinion Gear, and Tie Rods.",
            "Rack-and-Pinion Steering System is located in Front Chassis Subframe.",
        ],
        "expected_relationships": [
            ["Rack-and-Pinion Steering System", "consists_of", "Steering Wheel"],
            ["Rack-and-Pinion Steering System", "consists_of", "Steering Column"],
            ["Rack-and-Pinion Steering System", "consists_of", "Steering Rack"],
            ["Rack-and-Pinion Steering System", "consists_of", "Pinion Gear"],
            ["Rack-and-Pinion Steering System", "consists_of", "Tie Rods"],
            ["Rack-and-Pinion Steering System", "located_in", "Front Chassis Subframe"],
        ],
        "expected_nodes": ["Rack-and-Pinion Steering System", "Steering Wheel", "Steering Column", "Steering Rack", "Pinion Gear", "Tie Rods", "Front Chassis Subframe"],
        "expected_answer_elements": ["steering wheel", "steering column", "steering rack", "pinion gear", "tie rods", "front chassis subframe"],
        "supporting_sources": ["Bosch_Chassis_and_Electrical_Guide.txt"],
    },
    {
        "question_id": "Q28",
        "domain": "Steering and Suspension",
        "question": "What assists the Steering Column and what monitors the Steering Wheel?",
        "expected_intents": ["FUNCTION", "IDENTIFICATION"],
        "is_multi_intent": True,
        "anchor_entity": "Steering Wheel",
        "required_facts": [
            "Electric Power Steering Motor assists Steering Column.",
            "Steering Torque Sensor monitors Steering Wheel.",
        ],
        "expected_relationships": [
            ["Electric Power Steering Motor", "contributes_to", "Steering Column"],
            ["Steering Torque Sensor", "monitors", "Steering Wheel"],
        ],
        "expected_nodes": ["Electric Power Steering Motor", "Steering Column", "Steering Torque Sensor", "Steering Wheel"],
        "expected_answer_elements": ["electric power steering motor", "steering torque sensor"],
        "supporting_sources": ["Bosch_Chassis_and_Electrical_Guide.txt"],
    },
    {
        "question_id": "Q29",
        "domain": "Steering and Suspension",
        "question": "What components does the Suspension System consist of?",
        "expected_intents": ["COMPOSITION"],
        "is_multi_intent": False,
        "anchor_entity": "Suspension System",
        "required_facts": [
            "Suspension System consists of MacPherson Strut, Shock Absorber, Coil Spring, Control Arm, and Sway Bar."
        ],
        "expected_relationships": [
            ["Suspension System", "consists_of", "MacPherson Strut"],
            ["Suspension System", "consists_of", "Shock Absorber"],
            ["Suspension System", "consists_of", "Coil Spring"],
            ["Suspension System", "consists_of", "Control Arm"],
            ["Suspension System", "consists_of", "Sway Bar"],
        ],
        "expected_nodes": ["Suspension System", "MacPherson Strut", "Shock Absorber", "Coil Spring", "Control Arm", "Sway Bar"],
        "expected_answer_elements": ["macpherson strut", "shock absorber", "coil spring", "control arm", "sway bar"],
        "supporting_sources": ["Bosch_Chassis_and_Electrical_Guide.txt"],
    },
    {
        "question_id": "Q30",
        "domain": "Steering and Suspension",
        "question": "What are the functions of the Coil Spring, Shock Absorber, and Sway Bar?",
        "expected_intents": ["FUNCTION", "EFFECT"],
        "is_multi_intent": True,
        "anchor_entity": "Suspension System",
        "required_facts": [
            "Coil Spring supports Vehicle Curb Weight.",
            "Shock Absorber damps Suspension Oscillation.",
            "Sway Bar reduces Body Roll.",
        ],
        "expected_relationships": [
            ["Coil Spring", "supports", "Vehicle Curb Weight"],
            ["Shock Absorber", "damps", "Suspension Oscillation"],
            ["Sway Bar", "decreases", "Body Roll"],
        ],
        "expected_nodes": ["Coil Spring", "Vehicle Curb Weight", "Shock Absorber", "Suspension Oscillation", "Sway Bar", "Body Roll"],
        "expected_answer_elements": ["curb weight", "suspension oscillation", "body roll"],
        "supporting_sources": ["Bosch_Chassis_and_Electrical_Guide.txt"],
    },
    {
        "question_id": "Q31",
        "domain": "Steering and Suspension",
        "question": "What causes Steering Vibration?",
        "expected_intents": ["CAUSE"],
        "is_multi_intent": False,
        "anchor_entity": "Steering Vibration",
        "required_facts": [
            "Steering Vibration is caused by Unbalanced Wheels, Worn Tie Rods, or Misaligned Suspension."
        ],
        "expected_relationships": [
            ["Steering Vibration", "caused_by", "Unbalanced Wheels"],
            ["Steering Vibration", "caused_by", "Worn Tie Rods"],
            ["Steering Vibration", "caused_by", "Misaligned Suspension"],
        ],
        "expected_nodes": ["Steering Vibration", "Unbalanced Wheels", "Worn Tie Rods", "Misaligned Suspension"],
        "expected_answer_elements": ["unbalanced wheels", "worn tie rods", "misaligned suspension"],
        "supporting_sources": ["Bosch_Chassis_and_Electrical_Guide.txt"],
    },

    # --- 5. ELECTRICAL SYSTEMS ---
    {
        "question_id": "Q32",
        "domain": "Electrical Systems",
        "question": "What components does the Vehicle Electrical System consist of?",
        "expected_intents": ["COMPOSITION"],
        "is_multi_intent": False,
        "anchor_entity": "Vehicle Electrical System",
        "required_facts": [
            "Vehicle Electrical System consists of 12V Lead-Acid Battery, Alternator, Starter Motor, Voltage Regulator, Engine Control Unit, CAN Bus, and Wiring Harness."
        ],
        "expected_relationships": [
            ["Vehicle Electrical System", "consists_of", "12V Lead-Acid Battery"],
            ["Vehicle Electrical System", "consists_of", "Alternator"],
            ["Vehicle Electrical System", "consists_of", "Starter Motor"],
            ["Vehicle Electrical System", "consists_of", "Voltage Regulator"],
            ["Vehicle Electrical System", "consists_of", "Engine Control Unit"],
            ["Vehicle Electrical System", "consists_of", "CAN Bus"],
            ["Vehicle Electrical System", "consists_of", "Wiring Harness"],
        ],
        "expected_nodes": ["Vehicle Electrical System", "12V Lead-Acid Battery", "Alternator", "Starter Motor", "Voltage Regulator", "Engine Control Unit", "CAN Bus", "Wiring Harness"],
        "expected_answer_elements": ["12v lead-acid battery", "alternator", "starter motor", "voltage regulator", "engine control unit", "can bus", "wiring harness"],
        "supporting_sources": ["Bosch_Chassis_and_Electrical_Guide.txt"],
    },
    {
        "question_id": "Q33",
        "domain": "Electrical Systems",
        "question": "Where is the Alternator mounted, what does it charge, and at what voltage does it operate?",
        "expected_intents": ["LOCATION", "FUNCTION", "QUANTITY"],
        "is_multi_intent": True,
        "anchor_entity": "Alternator",
        "required_facts": [
            "Alternator is mounted in Engine Bay.",
            "Alternator charges 12V Lead-Acid Battery.",
            "Alternator typically operates at 13.8 to 14.4 V.",
        ],
        "expected_relationships": [
            ["Alternator", "located_in", "Engine Bay"],
            ["Alternator", "charges", "12V Lead-Acid Battery"],
            ["Alternator", "has_value", "13.8 to 14.4 V"],
        ],
        "expected_nodes": ["Alternator", "Engine Bay", "12V Lead-Acid Battery", "13.8 to 14.4 V"],
        "expected_answer_elements": ["engine bay", "12v lead-acid battery", "13.8", "14.4"],
        "supporting_sources": ["Bosch_Chassis_and_Electrical_Guide.txt"],
    },
    {
        "question_id": "Q34",
        "domain": "Electrical Systems",
        "question": "What does the Voltage Regulator regulate?",
        "expected_intents": ["FUNCTION"],
        "is_multi_intent": False,
        "anchor_entity": "Voltage Regulator",
        "required_facts": ["Voltage Regulator regulates Alternator Output Voltage."],
        "expected_relationships": [["Voltage Regulator", "regulates", "Alternator Output Voltage"]],
        "expected_nodes": ["Voltage Regulator", "Alternator Output Voltage"],
        "expected_answer_elements": ["alternator output voltage"],
        "supporting_sources": ["Bosch_Chassis_and_Electrical_Guide.txt"],
    },
    {
        "question_id": "Q35",
        "domain": "Electrical Systems",
        "question": "How do the 12V Lead-Acid Battery and Starter Motor start the Internal Combustion Engine?",
        "expected_intents": ["RELATIONSHIP", "FUNCTION"],
        "is_multi_intent": True,
        "anchor_entity": "Starter Motor",
        "required_facts": [
            "12V Lead-Acid Battery supplies starting current to Starter Motor.",
            "Starter Motor cranks Internal Combustion Engine.",
        ],
        "expected_relationships": [
            ["12V Lead-Acid Battery", "transfers_to", "Starter Motor"],
            ["Starter Motor", "cranks", "Internal Combustion Engine"],
        ],
        "expected_nodes": ["12V Lead-Acid Battery", "Starter Motor", "Internal Combustion Engine"],
        "expected_answer_elements": ["12v lead-acid battery", "crank", "internal combustion engine"],
        "supporting_sources": ["Bosch_Chassis_and_Electrical_Guide.txt"],
    },
    {
        "question_id": "Q36",
        "domain": "Electrical Systems",
        "question": "Which sensors does the Engine Control Unit monitor and how does it interact with the ABS Module?",
        "expected_intents": ["IDENTIFICATION", "RELATIONSHIP"],
        "is_multi_intent": True,
        "anchor_entity": "Engine Control Unit",
        "required_facts": [
            "Engine Control Unit monitors Crankshaft Position Sensor, Mass Airflow Sensor, and Oxygen Sensor.",
            "Engine Control Unit communicates with ABS Module via CAN Bus.",
        ],
        "expected_relationships": [
            ["Engine Control Unit", "monitors", "Crankshaft Position Sensor"],
            ["Engine Control Unit", "monitors", "Mass Airflow Sensor"],
            ["Engine Control Unit", "monitors", "Oxygen Sensor"],
            ["Engine Control Unit", "interacts_with", "ABS Module via CAN Bus"],
        ],
        "expected_nodes": ["Engine Control Unit", "Crankshaft Position Sensor", "Mass Airflow Sensor", "Oxygen Sensor", "ABS Module via CAN Bus"],
        "expected_answer_elements": ["crankshaft position sensor", "mass airflow sensor", "oxygen sensor", "abs module", "can bus"],
        "supporting_sources": ["Bosch_Chassis_and_Electrical_Guide.txt"],
    },
    {
        "question_id": "Q37",
        "domain": "Electrical Systems",
        "question": "What causes Electrical Brownout?",
        "expected_intents": ["CAUSE"],
        "is_multi_intent": False,
        "anchor_entity": "Electrical Brownout",
        "required_facts": [
            "Electrical Brownout is caused by Faulty Alternator, Corroded Battery Terminals, or Failing Voltage Regulator."
        ],
        "expected_relationships": [
            ["Electrical Brownout", "caused_by", "Faulty Alternator"],
            ["Electrical Brownout", "caused_by", "Corroded Battery Terminals"],
            ["Electrical Brownout", "caused_by", "Failing Voltage Regulator"],
        ],
        "expected_nodes": ["Electrical Brownout", "Faulty Alternator", "Corroded Battery Terminals", "Failing Voltage Regulator"],
        "expected_answer_elements": ["faulty alternator", "corroded battery terminals", "voltage regulator"],
        "supporting_sources": ["Bosch_Chassis_and_Electrical_Guide.txt"],
    },

    # --- 6. ELECTRIC VEHICLE SYSTEMS ---
    {
        "question_id": "Q38",
        "domain": "Electric Vehicle Systems",
        "question": "What components does the Electric Vehicle Powertrain consist of?",
        "expected_intents": ["COMPOSITION"],
        "is_multi_intent": False,
        "anchor_entity": "Electric Vehicle Powertrain",
        "required_facts": [
            "Electric Vehicle Powertrain consists of Lithium-Ion Traction Battery Pack, Battery Management System, Traction Inverter, Permanent Magnet Synchronous Motor, On-Board Charger, and DC-DC Converter."
        ],
        "expected_relationships": [
            ["Electric Vehicle Powertrain", "consists_of", "Lithium-Ion Traction Battery Pack"],
            ["Electric Vehicle Powertrain", "consists_of", "Battery Management System"],
            ["Electric Vehicle Powertrain", "consists_of", "Traction Inverter"],
            ["Electric Vehicle Powertrain", "consists_of", "Permanent Magnet Synchronous Motor"],
            ["Electric Vehicle Powertrain", "consists_of", "On-Board Charger"],
            ["Electric Vehicle Powertrain", "consists_of", "DC-DC Converter"],
        ],
        "expected_nodes": ["Electric Vehicle Powertrain", "Lithium-Ion Traction Battery Pack", "Battery Management System", "Traction Inverter", "Permanent Magnet Synchronous Motor", "On-Board Charger", "DC-DC Converter"],
        "expected_answer_elements": ["battery pack", "battery management system", "traction inverter", "synchronous motor", "on-board charger", "dc-dc converter"],
        "supporting_sources": ["ISO_26262_EV_Powertrain_Handbook.json"],
    },
    {
        "question_id": "Q39",
        "domain": "Electric Vehicle Systems",
        "question": "Where is the Lithium-Ion Traction Battery Pack mounted, what does it store, and at what voltage does it operate?",
        "expected_intents": ["LOCATION", "FUNCTION", "QUANTITY"],
        "is_multi_intent": True,
        "anchor_entity": "Lithium-Ion Traction Battery Pack",
        "required_facts": [
            "Lithium-Ion Traction Battery Pack is mounted in Underbody Chassis Floor.",
            "Lithium-Ion Traction Battery Pack stores High-Voltage Electrical Energy.",
            "Lithium-Ion Traction Battery Pack typically operates at 400 to 800 V.",
        ],
        "expected_relationships": [
            ["Lithium-Ion Traction Battery Pack", "located_in", "Underbody Chassis Floor"],
            ["Lithium-Ion Traction Battery Pack", "stores", "High-Voltage Electrical Energy"],
            ["Lithium-Ion Traction Battery Pack", "has_value", "400 to 800 V"],
        ],
        "expected_nodes": ["Lithium-Ion Traction Battery Pack", "Underbody Chassis Floor", "High-Voltage Electrical Energy", "400 to 800 V"],
        "expected_answer_elements": ["underbody chassis floor", "high-voltage electrical energy", "400", "800"],
        "supporting_sources": ["ISO_26262_EV_Powertrain_Handbook.json"],
    },
    {
        "question_id": "Q40",
        "domain": "Electric Vehicle Systems",
        "question": "What parameters does the Battery Management System monitor and what failure mode does it prevent?",
        "expected_intents": ["IDENTIFICATION", "PURPOSE"],
        "is_multi_intent": True,
        "anchor_entity": "Battery Management System",
        "required_facts": [
            "Battery Management System monitors Cell Voltage, Cell Temperature, and State of Charge.",
            "Battery Management System prevents Thermal Runaway.",
        ],
        "expected_relationships": [
            ["Battery Management System", "monitors", "Cell Voltage"],
            ["Battery Management System", "monitors", "Cell Temperature"],
            ["Battery Management System", "monitors", "State of Charge"],
            ["Battery Management System", "prevents", "Thermal Runaway"],
        ],
        "expected_nodes": ["Battery Management System", "Cell Voltage", "Cell Temperature", "State of Charge", "Thermal Runaway"],
        "expected_answer_elements": ["cell voltage", "cell temperature", "state of charge", "thermal runaway"],
        "supporting_sources": ["ISO_26262_EV_Powertrain_Handbook.json"],
    },
    {
        "question_id": "Q41",
        "domain": "Electric Vehicle Systems",
        "question": "How does the Traction Inverter convert power and supply the Permanent Magnet Synchronous Motor?",
        "expected_intents": ["PROCESS", "RELATIONSHIP"],
        "is_multi_intent": True,
        "anchor_entity": "Traction Inverter",
        "required_facts": [
            "Traction Inverter converts High-Voltage DC Power into Three-Phase AC Power.",
            "Traction Inverter supplies Three-Phase AC Power to Permanent Magnet Synchronous Motor.",
            "Permanent Magnet Synchronous Motor produces Instantaneous Drive Torque.",
        ],
        "expected_relationships": [
            ["High-Voltage DC Power", "transforms_into", "Three-Phase AC Power"],
            ["Traction Inverter", "transfers_to", "Permanent Magnet Synchronous Motor"],
            ["Permanent Magnet Synchronous Motor", "produces", "Instantaneous Drive Torque"],
        ],
        "expected_nodes": ["Traction Inverter", "High-Voltage DC Power", "Three-Phase AC Power", "Permanent Magnet Synchronous Motor", "Instantaneous Drive Torque"],
        "expected_answer_elements": ["high-voltage dc", "three-phase ac", "permanent magnet synchronous motor", "torque"],
        "supporting_sources": ["ISO_26262_EV_Powertrain_Handbook.json"],
    },
    {
        "question_id": "Q42",
        "domain": "Electric Vehicle Systems",
        "question": "Compare Hydraulic Braking System and Regenerative Braking System in terms of energy transformation.",
        "expected_intents": ["COMPARISON", "PROCESS"],
        "is_multi_intent": True,
        "anchor_entity": "Regenerative Braking System",
        "required_facts": [
            "Brake Pads in Hydraulic Braking System transform Kinetic Energy into Thermal Energy.",
            "Regenerative Braking System converts Vehicle Kinetic Energy into Electrical Energy and charges Lithium-Ion Traction Battery Pack.",
        ],
        "expected_relationships": [
            ["Vehicle Kinetic Energy", "transforms_into", "Electrical Energy"],
            ["Regenerative Braking System", "charges", "Lithium-Ion Traction Battery Pack"],
            ["Kinetic Energy", "transforms_into", "Thermal Energy"],
        ],
        "expected_nodes": ["Regenerative Braking System", "Vehicle Kinetic Energy", "Electrical Energy", "Lithium-Ion Traction Battery Pack"],
        "expected_answer_elements": ["thermal energy", "electrical energy", "traction battery"],
        "supporting_sources": ["ISO_26262_EV_Powertrain_Handbook.json", "SAE_Automotive_Systems_Manual.md"],
    },
    {
        "question_id": "Q43",
        "domain": "Electric Vehicle Systems",
        "question": "What components cool the Traction Battery Pack and Traction Inverter, and what charges the Traction Battery Pack?",
        "expected_intents": ["FUNCTION", "RELATIONSHIP"],
        "is_multi_intent": True,
        "anchor_entity": "Lithium-Ion Traction Battery Pack",
        "required_facts": [
            "Battery Thermal Management Loop cools Lithium-Ion Traction Battery Pack and Traction Inverter.",
            "Regenerative Braking System and On-Board Charger charge Lithium-Ion Traction Battery Pack.",
        ],
        "expected_relationships": [
            ["Battery Thermal Management Loop", "cools", "Lithium-Ion Traction Battery Pack"],
            ["Battery Thermal Management Loop", "cools", "Traction Inverter"],
            ["Regenerative Braking System", "charges", "Lithium-Ion Traction Battery Pack"],
            ["On-Board Charger", "charges", "Lithium-Ion Traction Battery Pack"],
        ],
        "expected_nodes": ["Battery Thermal Management Loop", "Lithium-Ion Traction Battery Pack", "Traction Inverter", "Regenerative Braking System", "On-Board Charger"],
        "expected_answer_elements": ["battery thermal management loop", "regenerative braking", "on-board charger"],
        "supporting_sources": ["ISO_26262_EV_Powertrain_Handbook.json"],
    },
    {
        "question_id": "Q44",
        "domain": "Electric Vehicle Systems",
        "question": "How does the DC-DC Converter interact with the 12V Lead-Acid Battery?",
        "expected_intents": ["RELATIONSHIP", "FUNCTION"],
        "is_multi_intent": True,
        "anchor_entity": "DC-DC Converter",
        "required_facts": ["DC-DC Converter supplies 12V DC Power to 12V Lead-Acid Battery."],
        "expected_relationships": [["DC-DC Converter", "transfers_to", "12V Lead-Acid Battery"]],
        "expected_nodes": ["DC-DC Converter", "12V Lead-Acid Battery"],
        "expected_answer_elements": ["12v dc", "12v lead-acid battery"],
        "supporting_sources": ["ISO_26262_EV_Powertrain_Handbook.json"],
    },
    {
        "question_id": "Q45",
        "domain": "Electric Vehicle Systems",
        "question": "What causes EV Range Reduction?",
        "expected_intents": ["CAUSE"],
        "is_multi_intent": False,
        "anchor_entity": "EV Range Reduction",
        "required_facts": [
            "EV Range Reduction is caused by Cold Ambient Temperature, High Aerodynamic Drag, or Aggressive Acceleration."
        ],
        "expected_relationships": [
            ["EV Range Reduction", "caused_by", "Cold Ambient Temperature"],
            ["EV Range Reduction", "caused_by", "High Aerodynamic Drag"],
            ["EV Range Reduction", "caused_by", "Aggressive Acceleration"],
        ],
        "expected_nodes": ["EV Range Reduction", "Cold Ambient Temperature", "High Aerodynamic Drag", "Aggressive Acceleration"],
        "expected_answer_elements": ["cold ambient temperature", "aerodynamic drag", "aggressive acceleration"],
        "supporting_sources": ["ISO_26262_EV_Powertrain_Handbook.json"],
    },
]


def export_evaluation_files() -> tuple[Path, Path]:
    rng = random.Random(SEED)
    questions_out: list[dict[str, Any]] = []
    gt_out: list[dict[str, Any]] = []

    # Deterministic ID ordering preserved
    indices = list(range(len(_QA_SPEC)))
    rng.shuffle(indices)  # verify deterministic RNG usage without altering canonical ID order

    for item in _QA_SPEC:
        questions_out.append({
            "question_id": item["question_id"],
            "domain": item["domain"],
            "question": item["question"],
            "expected_intents": item["expected_intents"],
            "is_multi_intent": item["is_multi_intent"],
            "anchor_entity": item["anchor_entity"],
        })
        gt_out.append({
            "question_id": item["question_id"],
            "domain": item["domain"],
            "question": item["question"],
            "required_facts": item["required_facts"],
            "expected_relationships": item["expected_relationships"],
            "expected_nodes": item["expected_nodes"],
            "expected_answer_elements": item["expected_answer_elements"],
            "supporting_sources": item["supporting_sources"],
        })

    q_path = BASE_DIR / "EVALUATION_QUESTIONS.json"
    g_path = BASE_DIR / "GROUND_TRUTH_ANSWERS.json"
    q_path.write_text(json.dumps({"seed": SEED, "count": len(questions_out), "questions": questions_out}, indent=2), encoding="utf-8")
    g_path.write_text(json.dumps({"seed": SEED, "count": len(gt_out), "ground_truth": gt_out}, indent=2), encoding="utf-8")
    return q_path, g_path


if __name__ == "__main__":
    qp, gp = export_evaluation_files()
    print(f"Exported {len(_QA_SPEC)} questions to {qp} and ground truth to {gp}")
