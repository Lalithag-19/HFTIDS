#!/usr/bin/env python3
"""
NLP-Enhanced SHAP Explanation Generator
Generates natural language summaries and explanations of SHAP-based anomaly detections
Uses NLP templates and contextual reasoning for human-readable security insights
"""

import os
import argparse
import json
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Tuple
import re


class FeatureDescriptor:
    """Maps technical feature names to natural language descriptions"""
    
    FEATURE_DESCRIPTIONS = {
        # TCP/Network Features
        "syn_count": "number of TCP SYN packets indicating connection initiation attempts",
        "syn_flag_number": "ratio of SYN flags in the traffic flow",
        "ack_count": "number of TCP ACK packets confirming data receipt",
        "ack_flag_number": "ratio of ACK flags in the traffic flow",
        "rst_count": "number of TCP RST packets forcibly closing connections",
        "rst_flag_number": "ratio of RST flags in the traffic flow",
        "fin_count": "number of TCP FIN packets gracefully closing connections",
        "fin_flag_number": "ratio of FIN flags in the traffic flow",
        "psh_flag_number": "ratio of PSH flags requesting immediate data delivery",
        
        # Protocol Types
        "TCP": "Transmission Control Protocol usage pattern",
        "UDP": "User Datagram Protocol usage pattern",
        "HTTP": "HTTP protocol usage indicating web traffic",
        "HTTPS": "HTTPS protocol usage indicating secure web traffic",
        "DNS": "Domain Name System query pattern",
        "DHCP": "Dynamic Host Configuration Protocol activity",
        "ICMP": "Internet Control Message Protocol usage",
        "ARP": "Address Resolution Protocol activity",
        "LLC": "Logical Link Control protocol usage",
        
        # Statistical Features
        "IAT": "Inter-Arrival Time between packets",
        "Number": "total number of packets in the flow",
        "Max": "maximum packet size observed",
        "Min": "minimum packet size observed",
        "AVG": "average packet size",
        "Std": "standard deviation of packet sizes",
        "Variance": "variance in packet sizes",
        "Header_Length": "size of packet headers",
        "Time_To_Live": "TTL value indicating packet hop count",
        
        # IP Version
        "IPv": "IP version (IPv4/IPv6) usage pattern",
        "Protocol Type": "network protocol type distribution"
    }
    
    @classmethod
    def get_description(cls, feature_name: str) -> str:
        """Get natural language description of a feature"""
        return cls.FEATURE_DESCRIPTIONS.get(feature_name, f"network metric '{feature_name}'")


class AttackPatternAnalyzer:
    """Analyzes feature patterns to identify specific attack types"""
    
    ATTACK_PATTERNS = {
        "SYN Flood": {
            "keywords": ["syn_count", "syn_flag_number"],
            "indicators": ["high SYN packet volume", "incomplete handshakes", "connection exhaustion"],
            "description": "A SYN flood attack attempts to overwhelm a target by sending numerous SYN requests without completing the TCP handshake, exhausting connection resources."
        },
        "DDoS": {
            "keywords": ["UDP", "Number", "IAT"],
            "indicators": ["unusual traffic volume", "rapid packet arrival", "multiple source patterns"],
            "description": "A Distributed Denial of Service attack floods the target with traffic from multiple sources to overwhelm its capacity and deny service to legitimate users."
        },
        "Port Scan": {
            "keywords": ["TCP", "rst_count", "syn_count"],
            "indicators": ["systematic port probing", "multiple connection attempts", "rapid RST responses"],
            "description": "A port scanning attack systematically probes network ports to identify open services and potential vulnerabilities."
        },
        "DNS Amplification": {
            "keywords": ["DNS", "UDP", "Max"],
            "indicators": ["large DNS responses", "spoofed source addresses", "amplified traffic volume"],
            "description": "A DNS amplification attack exploits open DNS resolvers to amplify traffic volume by sending small queries that generate large responses directed at the victim."
        },
        "HTTP Flood": {
            "keywords": ["HTTP", "HTTPS", "Number"],
            "indicators": ["excessive HTTP requests", "rapid request rate", "resource exhaustion"],
            "description": "An HTTP flood attack overwhelms a web server with legitimate-looking HTTP requests, consuming server resources and bandwidth."
        },
        "Connection Reset": {
            "keywords": ["rst_count", "rst_flag_number"],
            "indicators": ["abnormal RST packet frequency", "premature connection termination", "potential hijacking"],
            "description": "A connection reset attack disrupts established connections by injecting RST packets, potentially indicating connection hijacking or interference."
        },
        "Man-in-the-Middle": {
            "keywords": ["ARP", "DNS"],
            "indicators": ["ARP spoofing", "DNS poisoning", "traffic redirection"],
            "description": "A Man-in-the-Middle attack intercepts communication between two parties by positioning the attacker between them to eavesdrop or manipulate data."
        }
    }
    
    @classmethod
    def identify_attack(cls, top_features: List[str]) -> Tuple[str, Dict]:
        """Identify most likely attack type based on top contributing features"""
        scores = {}
        for attack_name, pattern in cls.ATTACK_PATTERNS.items():
            score = sum(1 for feat in top_features if any(kw in feat.lower() for kw in pattern["keywords"]))
            if score > 0:
                scores[attack_name] = score
        
        if scores:
            best_attack = max(scores.items(), key=lambda x: x[1])[0]
            return best_attack, cls.ATTACK_PATTERNS[best_attack]
        
        return "Unknown Anomaly", {
            "keywords": [],
            "indicators": ["unusual network behavior"],
            "description": "An unidentified anomaly pattern detected that requires further investigation."
        }


class NLPExplainerGenerator:
    """Generates natural language explanations from SHAP values and alerts"""
    
    def __init__(self):
        self.feature_descriptor = FeatureDescriptor()
        self.attack_analyzer = AttackPatternAnalyzer()
    
    def generate_executive_summary(self, alert: Dict) -> str:
        """Generate a concise executive summary of the alert"""
        severity = alert['severity']
        device = alert['device']
        confidence = alert['confidence']
        attack_type = alert.get('attack_type', 'Unknown')
        
        # Craft summary based on confidence level
        if confidence >= 90:
            confidence_phrase = "with very high confidence"
        elif confidence >= 70:
            confidence_phrase = "with high confidence"
        elif confidence >= 50:
            confidence_phrase = "with moderate confidence"
        else:
            confidence_phrase = "with low confidence"
        
        summary = f"A {severity.lower()} severity security anomaly was detected on device {device} " \
                  f"{confidence_phrase} ({confidence:.1f}%). "
        
        # Add attack type context
        top_features = [f['feature'] for f in alert['top_contributing_features']]
        attack_name, attack_info = self.attack_analyzer.identify_attack(top_features)
        
        summary += f"The behavioral pattern suggests a potential {attack_name}. "
        summary += attack_info['description']
        
        return summary
    
    def generate_feature_narrative(self, features: List[Dict]) -> str:
        """Generate narrative explanation of feature contributions"""
        if not features:
            return "No significant features identified."
        
        narratives = []
        narratives.append("The anomaly detection was primarily driven by the following network behaviors:\n")
        
        for i, feat in enumerate(features[:5], 1):
            feature_name = feat['feature']
            value = feat['value']
            shap = feat['shap_contribution']
            impact = feat['impact']
            
            # Get natural description
            description = self.feature_descriptor.get_description(feature_name)
            
            # Craft narrative sentence
            if shap > 0:
                strength = "significantly" if abs(shap) > 0.02 else "moderately"
                narrative = f"{i}. The {description} (value: {value:.4f}) {strength} contributed to the anomaly score "
                narrative += f"(impact: +{shap:.4f}). This indicates "
                
                # Add contextual interpretation
                if 'syn' in feature_name.lower() and value > 0.5:
                    narrative += "abnormal connection initiation patterns typical of SYN flood attacks."
                elif 'rst' in feature_name.lower() and value > 0.5:
                    narrative += "unusual connection termination behavior suggesting disruption attempts."
                elif 'udp' in feature_name.lower() and value > 0.5:
                    narrative += "elevated UDP traffic consistent with amplification attacks."
                elif 'http' in feature_name.lower():
                    narrative += "anomalous web traffic patterns requiring investigation."
                elif 'dns' in feature_name.lower():
                    narrative += "suspicious DNS activity potentially indicating tunneling or amplification."
                else:
                    narrative += f"deviation from normal {feature_name} patterns."
            else:
                narrative = f"{i}. The {description} showed normal behavior (impact: {shap:.4f})."
            
            narratives.append(narrative)
        
        return "\n".join(narratives)
    
    def generate_threat_assessment(self, alert: Dict) -> Dict[str, str]:
        """Generate multi-faceted threat assessment"""
        top_features = [f['feature'] for f in alert['top_contributing_features']]
        attack_name, attack_info = self.attack_analyzer.identify_attack(top_features)
        
        assessment = {
            "threat_type": attack_name,
            "threat_description": attack_info['description'],
            "potential_impact": self._assess_impact(attack_name, alert['severity']),
            "urgency": self._assess_urgency(alert['confidence'], alert['severity']),
            "business_context": self._provide_business_context(attack_name, alert['device'])
        }
        
        return assessment
    
    def _assess_impact(self, attack_type: str, severity: str) -> str:
        """Assess potential business impact"""
        impact_map = {
            "SYN Flood": "Service disruption affecting device availability and network performance. "
                        "May lead to connection timeouts and inability to serve legitimate requests.",
            "DDoS": "Severe service degradation or complete outage. Potential revenue loss and "
                   "reputation damage from prolonged unavailability.",
            "Port Scan": "Information gathering phase potentially preceding a targeted attack. "
                        "Exposes vulnerable services and security gaps.",
            "DNS Amplification": "Network bandwidth exhaustion and service disruption. Collateral "
                                "damage possible if device is used as amplifier.",
            "HTTP Flood": "Web service degradation or failure. Loss of customer access and potential "
                         "e-commerce revenue impact.",
            "Connection Reset": "Disruption of active sessions and data transmission failures. "
                              "Potential data integrity issues.",
            "Man-in-the-Middle": "Critical security breach with potential for data theft, credential "
                                "compromise, and unauthorized access to sensitive information."
        }
        
        base_impact = impact_map.get(attack_type, "Potential disruption to normal network operations "
                                                  "requiring immediate investigation.")
        
        if severity == "CRITICAL":
            return f"CRITICAL IMPACT: {base_impact} Immediate action required to prevent system compromise."
        elif severity == "HIGH":
            return f"HIGH IMPACT: {base_impact} Prompt response needed."
        else:
            return f"MODERATE IMPACT: {base_impact}"
    
    def _assess_urgency(self, confidence: float, severity: str) -> str:
        """Assess urgency of response"""
        if severity == "CRITICAL" and confidence >= 80:
            return "IMMEDIATE - Respond within 15 minutes. Activate incident response team."
        elif severity in ["CRITICAL", "HIGH"] and confidence >= 60:
            return "URGENT - Respond within 1 hour. Escalate to security operations."
        elif confidence >= 50:
            return "ELEVATED - Respond within 4 hours. Monitor and investigate."
        else:
            return "ROUTINE - Respond within 24 hours. Standard investigation procedures."
    
    def _provide_business_context(self, attack_type: str, device: str) -> str:
        """Provide business context for the alert"""
        device_type = "medical IoT device" if "ECG" in device or "BP" in device else "IoT device"
        
        context = f"The affected {device_type} ({device}) "
        
        if "ECG" in device or "BP" in device:
            context += "is part of critical healthcare infrastructure. Disruption may affect patient monitoring "
            context += "and potentially compromise patient safety. Regulatory compliance (HIPAA) considerations apply."
        else:
            context += "is part of the operational IoT infrastructure. Compromise may affect network integrity "
            context += "and provide a foothold for lateral movement attacks."
        
        return context
    
    def generate_full_nlp_report(self, alert: Dict) -> Dict:
        """Generate comprehensive NLP-enhanced report"""
        report = {
            "alert_id": f"{alert['device']}_{alert['timestamp'].replace(' ', '_').replace(':', '')}",
            "timestamp": alert['timestamp'],
            "device": alert['device'],
            "raw_metrics": {
                "severity": alert['severity'],
                "confidence": alert['confidence'],
                "reconstruction_error": alert['reconstruction_error'],
                "threshold": alert['threshold']
            },
            "executive_summary": self.generate_executive_summary(alert),
            "detailed_analysis": self.generate_feature_narrative(alert['top_contributing_features']),
            "threat_assessment": self.generate_threat_assessment(alert),
            "recommended_actions": self._enhance_recommendations(alert['recommended_actions']),
            "technical_details": alert['top_contributing_features']
        }
        
        return report
    
    def _enhance_recommendations(self, actions: List[str]) -> List[Dict[str, str]]:
        """Enhance recommendations with priority and context"""
        enhanced = []
        priorities = ["IMMEDIATE", "SHORT-TERM", "MEDIUM-TERM", "LONG-TERM", "PREVENTIVE"]
        
        for i, action in enumerate(actions):
            priority = priorities[min(i, len(priorities) - 1)]
            enhanced.append({
                "priority": priority,
                "action": action,
                "rationale": self._get_action_rationale(action)
            })
        
        return enhanced
    
    def _get_action_rationale(self, action: str) -> str:
        """Provide rationale for recommended actions"""
        action_lower = action.lower()
        
        if "firewall" in action_lower or "block" in action_lower:
            return "Prevent further malicious traffic from reaching the target."
        elif "log" in action_lower or "investigate" in action_lower:
            return "Gather forensic evidence to understand attack scope and origin."
        elif "rate limit" in action_lower:
            return "Mitigate attack impact while maintaining service for legitimate users."
        elif "enable" in action_lower:
            return "Activate protective measures to enhance security posture."
        elif "verify" in action_lower or "check" in action_lower:
            return "Confirm attack indicators and assess damage extent."
        else:
            return "Support comprehensive incident response and remediation."


def process_alerts_file(input_file: str, output_dir: str):
    """Process existing alerts file and generate NLP reports"""
    print(f"\nProcessing alerts: {input_file}")
    
    with open(input_file, 'r') as f:
        alerts = json.load(f)
    
    generator = NLPExplainerGenerator()
    nlp_reports = []
    
    for alert in alerts:
        nlp_report = generator.generate_full_nlp_report(alert)
        nlp_reports.append(nlp_report)
    
    # Save NLP-enhanced reports
    base_name = os.path.basename(input_file).replace('alerts_', 'nlp_report_')
    output_path = os.path.join(output_dir, base_name)
    
    with open(output_path, 'w') as f:
        json.dump(nlp_reports, f, indent=2)
    
    print(f"✓ Generated NLP report: {output_path}")
    
    # Also generate human-readable text version
    text_output = output_path.replace('.json', '.txt')
    with open(text_output, 'w') as f:
        for i, report in enumerate(nlp_reports, 1):
            f.write(f"\n{'='*80}\n")
            f.write(f"ALERT REPORT #{i}\n")
            f.write(f"{'='*80}\n\n")
            f.write(f"Alert ID: {report['alert_id']}\n")
            f.write(f"Timestamp: {report['timestamp']}\n")
            f.write(f"Device: {report['device']}\n")
            f.write(f"Severity: {report['raw_metrics']['severity']}\n")
            f.write(f"Confidence: {report['raw_metrics']['confidence']:.1f}%\n\n")
            
            f.write(f"EXECUTIVE SUMMARY\n")
            f.write(f"{'-'*80}\n")
            f.write(f"{report['executive_summary']}\n\n")
            
            f.write(f"DETAILED ANALYSIS\n")
            f.write(f"{'-'*80}\n")
            f.write(f"{report['detailed_analysis']}\n\n")
            
            f.write(f"THREAT ASSESSMENT\n")
            f.write(f"{'-'*80}\n")
            for key, value in report['threat_assessment'].items():
                f.write(f"{key.replace('_', ' ').title()}: {value}\n\n")
            
            f.write(f"RECOMMENDED ACTIONS\n")
            f.write(f"{'-'*80}\n")
            for j, action in enumerate(report['recommended_actions'], 1):
                f.write(f"{j}. [{action['priority']}] {action['action']}\n")
                f.write(f"   Rationale: {action['rationale']}\n\n")
    
    print(f"✓ Generated readable report: {text_output}")
    
    return nlp_reports


def main():
    parser = argparse.ArgumentParser(description="NLP-Enhanced SHAP Explanation Generator")
    parser.add_argument("--alert_file", help="Path to specific alert JSON file")
    parser.add_argument("--alert_dir", default="outputs/alerts", help="Directory containing alert files")
    parser.add_argument("--out_dir", default="outputs/nlp_reports", help="Output directory for NLP reports")
    parser.add_argument("--process_all", action="store_true", help="Process all alerts in directory")
    args = parser.parse_args()
    
    os.makedirs(args.out_dir, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"NLP-Enhanced SHAP Explanation Generator")
    print(f"{'='*80}")
    
    if args.alert_file:
        process_alerts_file(args.alert_file, args.out_dir)
    elif args.process_all:
        alert_files = [f for f in os.listdir(args.alert_dir) if f.endswith('.json')]
        print(f"\nFound {len(alert_files)} alert files to process")
        
        for alert_file in alert_files:
            input_path = os.path.join(args.alert_dir, alert_file)
            process_alerts_file(input_path, args.out_dir)
    else:
        print("\nPlease specify --alert_file or --process_all")
        return
    
    print(f"\n{'='*80}")
    print(f"NLP Report Generation Complete!")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
