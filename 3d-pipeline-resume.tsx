import React, { useState, useEffect, useRef } from 'react';
import { Database, Code, Briefcase, Award, Mail, Linkedin, Github, X, ExternalLink, TrendingUp, Users, Clock, Zap, Target } from 'lucide-react';

export default function DataPipelineResume() {
  const canvasRef = useRef(null);
  const [selectedNode, setSelectedNode] = useState(null);
  const [hoveredNode, setHoveredNode] = useState(null);
  const [rotation, setRotation] = useState({ x: 0.2, y: 0 });
  const [isDragging, setIsDragging] = useState(false);
  const [dragStart, setDragStart] = useState({ x: 0, y: 0 });
  const [zoom, setZoom] = useState(1);
  const [detailView, setDetailView] = useState('overview');
  const animationRef = useRef(null);
  const particlesRef = useRef([]);

  // EDIT YOUR DATA HERE - Now with RICH details
  const resumeData = {
    personal: {
      name: "Alex Rivera",
      title: "Senior Data Engineer",
      tagline: "Building scalable data infrastructure for ML & Analytics",
      email: "alex.rivera@example.com",
      linkedin: "linkedin.com/in/alexrivera",
      github: "github.com/alexrivera",
      location: "San Francisco, CA",
      yearsExp: 6
    },
    
    nodes: {
      skills: [
        { 
          id: 's1', 
          name: 'Python', 
          category: 'Language', 
          color: '#3b82f6', 
          x: -3, y: 2, z: 0,
          proficiency: 'Expert',
          yearsUsed: 6,
          description: 'Primary language for data engineering, building ETL pipelines, data processing frameworks, and automation tools',
          usedIn: ['Real-Time Analytics', 'Data Quality Framework', 'ML Feature Store'],
          libraries: ['Pandas', 'PySpark', 'FastAPI', 'Airflow', 'SQLAlchemy']
        },
        { 
          id: 's2', 
          name: 'Apache Spark', 
          category: 'Big Data', 
          color: '#8b5cf6', 
          x: -3, y: 0, z: 0,
          proficiency: 'Expert',
          yearsUsed: 5,
          description: 'Distributed data processing engine for batch and streaming workloads at scale',
          usedIn: ['Real-Time Analytics', 'ML Feature Store'],
          achievements: ['Optimized jobs processing 10TB+ daily', 'Built custom Spark operators for complex transformations']
        },
        { 
          id: 's3', 
          name: 'Kafka', 
          category: 'Streaming', 
          color: '#8b5cf6', 
          x: -3, y: -2, z: 0,
          proficiency: 'Advanced',
          yearsUsed: 4,
          description: 'Event streaming platform for real-time data pipelines and streaming applications',
          usedIn: ['Real-Time Analytics'],
          achievements: ['Managed clusters handling 10M+ events/day', 'Implemented exactly-once semantics']
        },
        { 
          id: 's4', 
          name: 'AWS', 
          category: 'Cloud', 
          color: '#10b981', 
          x: -2, y: 1, z: -1,
          proficiency: 'Expert',
          yearsUsed: 5,
          description: 'Cloud infrastructure for data lakes, warehouses, and processing',
          usedIn: ['Real-Time Analytics', 'Data Quality Framework', 'ML Feature Store'],
          services: ['S3', 'EMR', 'Glue', 'Redshift', 'Lambda', 'Kinesis', 'Athena']
        },
        { 
          id: 's5', 
          name: 'SQL', 
          category: 'Database', 
          color: '#f59e0b', 
          x: -2, y: -1, z: -1,
          proficiency: 'Expert',
          yearsUsed: 6,
          description: 'Query optimization, database design, and data modeling across various SQL databases',
          usedIn: ['Data Quality Framework'],
          databases: ['PostgreSQL', 'Redshift', 'MySQL', 'Snowflake']
        }
      ],
      
      experience: [
        { 
          id: 'e1', 
          name: 'Senior Data Engineer',
          company: 'TechCorp',
          period: 'Jan 2022 - Present',
          duration: '2.5 years',
          category: 'Experience',
          color: '#06b6d4',
          x: 0, y: 1.5, z: 0,
          location: 'San Francisco, CA',
          teamSize: '12-person data team',
          role: 'Technical lead for real-time data infrastructure',
          keyMetrics: [
            { label: 'Data Processed', value: '10M+ events/day', icon: 'database' },
            { label: 'Cost Reduction', value: '40%', icon: 'trending' },
            { label: 'Team Growth', value: 'Mentored 3 engineers', icon: 'users' },
            { label: 'Uptime', value: '99.95%', icon: 'zap' }
          ],
          achievements: [
            {
              title: 'Real-Time Data Platform',
              description: 'Architected and built from scratch a real-time analytics platform processing 10M+ events per day',
              impact: 'Enabled 100+ business users to make data-driven decisions with sub-second latency',
              tech: ['Kafka', 'Spark Streaming', 'Cassandra', 'Python'],
              metrics: ['Sub-second query latency', '99.95% uptime', '5M events/hour peak']
            },
            {
              title: 'Cost Optimization Initiative',
              description: 'Led comprehensive AWS infrastructure optimization project',
              impact: 'Reduced monthly data processing costs by 40% ($80K/year savings) without performance degradation',
              tech: ['AWS EMR', 'Spot Instances', 'S3 Lifecycle Policies'],
              metrics: ['40% cost reduction', 'Zero performance impact', '$80K annual savings']
            },
            {
              title: 'Data Quality Framework',
              description: 'Designed and implemented automated data quality monitoring and validation system',
              impact: 'Caught 95% of data anomalies before reaching production, reducing incident response time by 60%',
              tech: ['Python', 'Airflow', 'Great Expectations', 'Grafana'],
              metrics: ['95% anomaly detection', '60% faster incident response', '20+ data sources monitored']
            }
          ],
          technologies: ['Python', 'Apache Spark', 'Kafka', 'AWS', 'Airflow', 'PostgreSQL', 'Redis', 'Docker'],
          responsibilities: [
            'Lead technical design for data infrastructure projects',
            'Mentor junior engineers and conduct code reviews',
            'Optimize data pipelines for performance and cost',
            'Collaborate with ML teams on feature engineering infrastructure'
          ]
        },
        { 
          id: 'e2', 
          name: 'Data Engineer',
          company: 'StartupXYZ',
          period: 'Mar 2020 - Dec 2021',
          duration: '1.8 years',
          category: 'Experience',
          color: '#06b6d4',
          x: 0, y: -1.5, z: 0,
          location: 'Remote',
          teamSize: '5-person data team',
          role: 'Full-stack data engineer',
          keyMetrics: [
            { label: 'Data Migration', value: '500GB+ daily', icon: 'database' },
            { label: 'Deploy Time', value: '60% faster', icon: 'clock' },
            { label: 'Pipeline Uptime', value: '99.5%', icon: 'zap' },
            { label: 'Data Sources', value: '15+ integrated', icon: 'target' }
          ],
          achievements: [
            {
              title: 'Cloud Migration Project',
              description: 'Migrated legacy on-premise ETL processes to modern cloud-based architecture',
              impact: 'Reduced infrastructure costs by 30% and improved pipeline reliability',
              tech: ['Azure Data Factory', 'Python', 'SQL', 'Docker'],
              metrics: ['30% cost reduction', '99.5% uptime', '15 data sources migrated']
            },
            {
              title: 'CI/CD for Data Pipelines',
              description: 'Implemented automated testing and deployment for data workflows',
              impact: 'Reduced deployment time from 4 hours to 30 minutes, eliminated manual deployment errors',
              tech: ['GitHub Actions', 'Airflow', 'Terraform', 'pytest'],
              metrics: ['60% faster deployments', 'Zero deployment failures', '100% test coverage']
            },
            {
              title: 'Data Lake Architecture',
              description: 'Built data lake infrastructure handling 500GB+ daily ingestion',
              impact: 'Unified 15+ disparate data sources into single queryable repository',
              tech: ['AWS S3', 'Glue', 'Athena', 'Parquet'],
              metrics: ['500GB+ daily ingestion', '15 data sources', '10x query performance improvement']
            }
          ],
          technologies: ['Python', 'SQL', 'Azure', 'AWS', 'Airflow', 'Docker', 'Terraform'],
          responsibilities: [
            'Build and maintain ETL pipelines for analytics',
            'Design data warehouse schemas and models',
            'Implement data quality checks and monitoring',
            'Support data analysts and scientists with infrastructure'
          ]
        }
      ],
      
      projects: [
        {
          id: 'p1',
          name: 'Real-Time Analytics Platform',
          category: 'Project',
          color: '#ec4899',
          x: 3, y: 2, z: 0,
          status: 'Production',
          timeline: '6 months (Q2-Q4 2023)',
          team: '3 engineers, 1 PM',
          overview: 'End-to-end streaming analytics platform enabling real-time business intelligence and operational dashboards',
          businessImpact: 'Enabled 100+ business users to access real-time metrics, reducing decision-making time from days to minutes. Generated $2M additional revenue through faster customer insights.',
          technicalHighlights: [
            'Built fault-tolerant streaming pipeline with exactly-once processing semantics',
            'Implemented dynamic schema evolution to handle changing data formats',
            'Designed low-latency serving layer with Redis caching',
            'Created custom Kafka connectors for legacy system integration'
          ],
          challenges: [
            'Handling late-arriving data and out-of-order events',
            'Maintaining exactly-once semantics at scale',
            'Optimizing for both throughput and latency'
          ],
          solutions: [
            'Implemented watermarking and windowing strategies',
            'Used Kafka transactions with idempotent producers',
            'Deployed tiered storage with hot/cold data paths'
          ],
          metrics: {
            performance: [
              { label: 'Latency', value: 'Sub-second (p99 < 800ms)' },
              { label: 'Throughput', value: '5M events/hour peak' },
              { label: 'Uptime', value: '99.9% SLA' }
            ],
            scale: [
              { label: 'Daily Events', value: '10M+' },
              { label: 'Data Sources', value: '8 systems' },
              { label: 'Active Users', value: '100+' }
            ],
            business: [
              { label: 'Revenue Impact', value: '$2M additional revenue' },
              { label: 'Decision Speed', value: 'Days → Minutes' },
              { label: 'User Adoption', value: '100+ monthly active users' }
            ]
          },
          tech: ['Kafka', 'Spark Streaming', 'Cassandra', 'Redis', 'Python', 'React'],
          links: [
            { label: 'Architecture Doc', url: '#' },
            { label: 'Case Study', url: '#' }
          ]
        },
        {
          id: 'p2',
          name: 'Data Quality Framework',
          category: 'Project',
          color: '#ec4899',
          x: 3, y: 0, z: 0,
          status: 'Production',
          timeline: '4 months (Q1 2023)',
          team: '2 engineers',
          overview: 'Automated data validation, monitoring, and alerting system ensuring data reliability across all pipelines',
          businessImpact: 'Reduced data incidents by 85% and saved ~40 hours/month in manual data quality checks. Prevented $500K in potential losses from bad data.',
          technicalHighlights: [
            'Built custom expectation engine with 50+ validation rules',
            'Integrated with existing Airflow DAGs for automated checks',
            'Created real-time anomaly detection using statistical methods',
            'Implemented data lineage tracking for root cause analysis'
          ],
          challenges: [
            'Balancing comprehensive checks with pipeline performance',
            'Reducing false positive alerts',
            'Scaling validation across 20+ data sources'
          ],
          solutions: [
            'Implemented tiered validation (critical vs non-critical)',
            'Used ML-based anomaly detection to reduce false positives',
            'Built distributed validation framework using Spark'
          ],
          metrics: {
            performance: [
              { label: 'Detection Rate', value: '95% anomalies caught' },
              { label: 'False Positives', value: 'Reduced by 70%' },
              { label: 'Validation Speed', value: '<5min for 1TB' }
            ],
            scale: [
              { label: 'Data Sources', value: '20+ monitored' },
              { label: 'Daily Checks', value: '10,000+ validations' },
              { label: 'Rules Configured', value: '200+ active rules' }
            ],
            business: [
              { label: 'Incident Reduction', value: '85% fewer incidents' },
              { label: 'Time Saved', value: '40 hours/month' },
              { label: 'Loss Prevention', value: '$500K protected' }
            ]
          },
          tech: ['Python', 'Airflow', 'Great Expectations', 'PostgreSQL', 'Grafana', 'Slack API'],
          links: [
            { label: 'GitHub Repo', url: '#' },
            { label: 'Technical Blog', url: '#' }
          ]
        },
        {
          id: 'p3',
          name: 'ML Feature Store',
          category: 'Project',
          color: '#ec4899',
          x: 3, y: -2, z: 0,
          status: 'Production',
          timeline: '5 months (Q3-Q4 2022)',
          team: '2 data engineers, 2 ML engineers',
          overview: 'Centralized feature engineering and serving platform enabling consistent features across training and inference',
          businessImpact: 'Reduced ML feature development time from weeks to days. Enabled 5 new ML models to reach production 3x faster.',
          technicalHighlights: [
            'Built unified offline/online feature serving architecture',
            'Implemented point-in-time correct feature retrieval',
            'Created feature versioning and lineage tracking system',
            'Optimized for <10ms p99 latency in online serving'
          ],
          challenges: [
            'Maintaining consistency between batch and streaming features',
            'Achieving low-latency serving at scale',
            'Managing feature versioning and dependencies'
          ],
          solutions: [
            'Used dual-write pattern with eventual consistency checks',
            'Implemented Redis-based caching with smart prefetching',
            'Built DAG-based dependency management system'
          ],
          metrics: {
            performance: [
              { label: 'Online Latency', value: '<10ms (p99)' },
              { label: 'Batch Throughput', value: '1TB/hour' },
              { label: 'Feature Freshness', value: '<5min' }
            ],
            scale: [
              { label: 'Features', value: '500+ active features' },
              { label: 'ML Models', value: '12 models served' },
              { label: 'Daily Requests', value: '100M+ predictions' }
            ],
            business: [
              { label: 'Dev Time', value: 'Weeks → Days' },
              { label: 'Model Velocity', value: '3x faster to production' },
              { label: 'Feature Reuse', value: '60% cross-model reuse' }
            ]
          },
          tech: ['Python', 'Spark', 'Redis', 'PostgreSQL', 'AWS S3', 'FastAPI'],
          links: [
            { label: 'Documentation', url: '#' },
            { label: 'Conference Talk', url: '#' }
          ]
        }
      ]
    }
  };

  const connections = [
    { from: 's1', to: 'e1' }, { from: 's2', to: 'e1' }, { from: 's3', to: 'e1' }, { from: 's4', to: 'e1' },
    { from: 's1', to: 'e2' }, { from: 's5', to: 'e2' }, { from: 's4', to: 'e2' },
    { from: 'e1', to: 'p1' }, { from: 'e1', to: 'p2' },
    { from: 'e2', to: 'p2' }, { from: 'e2', to: 'p3' }, { from: 'e1', to: 'p3' }
  ];

  const allNodes = [...resumeData.nodes.skills, ...resumeData.nodes.experience, ...resumeData.nodes.projects];

  useEffect(() => {
    particlesRef.current = connections.flatMap(conn => {
      return Array.from({ length: 3 }, (_, i) => ({
        connectionId: `${conn.from}-${conn.to}`,
        progress: i * 0.33,
        speed: 0.003 + Math.random() * 0.002
      }));
    });
  }, []);

  const project3D = (x, y, z, rotX, rotY, zoom) => {
    const distance = 8;
    let x1 = x * Math.cos(rotY) - z * Math.sin(rotY);
    let z1 = x * Math.sin(rotY) + z * Math.cos(rotY);
    let y1 = y * Math.cos(rotX) - z1 * Math.sin(rotX);
    let z2 = y * Math.sin(rotX) + z1 * Math.cos(rotX);
    const scale = (distance / (distance + z2)) * zoom * 80;
    return { x: x1 * scale + 400, y: y1 * scale + 300, scale: scale / 80, z: z2 };
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    
    const animate = () => {
      ctx.clearRect(0, 0, 800, 600);
      particlesRef.current.forEach(particle => {
        particle.progress += particle.speed;
        if (particle.progress > 1) particle.progress = 0;
      });

      const projectedNodes = allNodes.map(node => ({
        ...node,
        projected: project3D(node.x, node.y, node.z, rotation.x, rotation.y, zoom)
      })).sort((a, b) => a.projected.z - b.projected.z);

      connections.forEach(conn => {
        const fromNode = allNodes.find(n => n.id === conn.from);
        const toNode = allNodes.find(n => n.id === conn.to);
        
        if (fromNode && toNode) {
          const from = project3D(fromNode.x, fromNode.y, fromNode.z, rotation.x, rotation.y, zoom);
          const to = project3D(toNode.x, toNode.y, toNode.z, rotation.x, rotation.y, zoom);
          
          ctx.strokeStyle = 'rgba(148, 163, 184, 0.3)';
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(from.x, from.y);
          ctx.lineTo(to.x, to.y);
          ctx.stroke();
          
          const particles = particlesRef.current.filter(p => p.connectionId === `${conn.from}-${conn.to}`);
          particles.forEach(particle => {
            const x = from.x + (to.x - from.x) * particle.progress;
            const y = from.y + (to.y - from.y) * particle.progress;
            
            ctx.fillStyle = fromNode.color;
            ctx.shadowBlur = 10;
            ctx.shadowColor = fromNode.color;
            ctx.beginPath();
            ctx.arc(x, y, 3, 0, Math.PI * 2);
            ctx.fill();
            ctx.shadowBlur = 0;
          });
        }
      });

      projectedNodes.forEach(node => {
        const pos = node.projected;
        const isHovered = hoveredNode === node.id;
        const isSelected = selectedNode?.id === node.id;
        const radius = (isHovered || isSelected ? 40 : 30) * pos.scale;
        
        ctx.shadowBlur = isHovered || isSelected ? 20 : 10;
        ctx.shadowColor = node.color;
        ctx.fillStyle = node.color;
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, radius, 0, Math.PI * 2);
        ctx.fill();
        
        ctx.fillStyle = 'rgba(15, 23, 42, 0.8)';
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, radius * 0.7, 0, Math.PI * 2);
        ctx.fill();
        ctx.shadowBlur = 0;
        
        ctx.fillStyle = '#fff';
        ctx.font = `${12 * pos.scale}px sans-serif`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        const maxWidth = radius * 1.5;
        const words = node.name.split(' ');
        
        if (words.length > 1 && ctx.measureText(node.name).width > maxWidth) {
          ctx.fillText(words[0], pos.x, pos.y - 6 * pos.scale);
          ctx.fillText(words.slice(1).join(' '), pos.x, pos.y + 6 * pos.scale);
        } else {
          ctx.fillText(node.name, pos.x, pos.y);
        }
      });
      
      animationRef.current = requestAnimationFrame(animate);
    };
    
    animate();
    return () => { if (animationRef.current) cancelAnimationFrame(animationRef.current); };
  }, [rotation, zoom, hoveredNode, selectedNode]);

  const handleMouseDown = (e) => {
    const rect = canvasRef.current.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    
    const clickedNode = allNodes.find(node => {
      const pos = project3D(node.x, node.y, node.z, rotation.x, rotation.y, zoom);
      const distance = Math.sqrt(Math.pow(x - pos.x, 2) + Math.pow(y - pos.y, 2));
      return distance < 30 * pos.scale;
    });
    
    if (clickedNode) {
      setSelectedNode(clickedNode);
      setDetailView('overview');
    } else {
      setIsDragging(true);
      setDragStart({ x: e.clientX, y: e.clientY });
    }
  };

  const handleMouseMove = (e) => {
    const rect = canvasRef.current.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    
    if (isDragging) {
      const dx = e.clientX - dragStart.x;
      const dy = e.clientY - dragStart.y;
      setRotation(prev => ({ x: prev.x + dy * 0.005, y: prev.y + dx * 0.005 }));
      setDragStart({ x: e.clientX, y: e.clientY });
    } else {
      const hovered = allNodes.find(node => {
        const pos = project3D(node.x, node.y, node.z, rotation.x, rotation.y, zoom);
        const distance = Math.sqrt(Math.pow(x - pos.x, 2) + Math.pow(y - pos.y, 2));
        return distance < 30 * pos.scale;
      });
      setHoveredNode(hovered?.id || null);
      canvasRef.current.style.cursor = hovered ? 'pointer' : isDragging ? 'grabbing' : 'grab';
    }
  };

  const handleMouseUp = () => setIsDragging(false);
  const handleWheel = (e) => {
    e.preventDefault();
    setZoom(prev => Math.max(0.5, Math.min(2, prev - e.deltaY * 0.001)));
  };

  const getIcon = (iconName) => {
    const icons = {
      database: Database,
      trending: TrendingUp,
      users: Users,
      clock: Clock,
      zap: Zap,
      target: Target
    };
    return icons[iconName] || Database;
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-950 via-slate-900 to-slate-950 text-white overflow-hidden">
      <div className="absolute top-0 left-0 right-0 z-20 bg-slate-900/50 backdrop-blur-lg border-b border-slate-800">
        <div className="max-w-7xl mx-auto px-6 py-4 flex justify-between items-center">
          <div>
            <h1 className="text-2xl font-bold bg-gradient-to-r from-blue-400 via-purple-400 to-pink-400 bg-clip-text text-transparent">
              {resumeData.personal.name}
            </h1>
            <p className="text-sm text-slate-400">{resumeData.personal.title}</p>
          </div>
          <div className="flex gap-3">
            <a href={`mailto:${resumeData.personal.email}`} className="p-2 hover:bg-slate-800 rounded-lg transition-colors">
              <Mail className="w-5 h-5" />
            </a>
            <a href={`https://${resumeData.personal.linkedin}`} target="_blank" rel="noopener noreferrer" className="p-2 hover:bg-slate-800 rounded-lg transition-colors">
              <Linkedin className="w-5 h-5" />
            </a>
            <a href={`https://${resumeData.personal.github}`} target="_blank" rel="noopener noreferrer" className="p-2 hover:bg-slate-800 rounded-lg transition-colors">
              <Github className="w-5 h-5" />
            </a>
          </div>
        </div>
      </div>

      <div className="absolute top-24 left-6 z-10 bg-slate-900/80 backdrop-blur-lg rounded-lg p-4 border border-slate-800 max-w-xs">
        <h3 className="font-semibold mb-2 flex items-center gap-2">
          <Database className="w-4 h-4 text-blue-400" />
          Interactive Pipeline
        </h3>
        <div className="text-sm text-slate-400 space-y-1">
          <p>🖱️ <strong>Drag</strong> to rotate</p>
          <p>🔍 <strong>Scroll</strong> to zoom</p>
          <p>👆 <strong>Click</strong> for details</p>
        </div>
      </div>

      <div className="absolute top-24 right-6 z-10 bg-slate-900/80 backdrop-blur-lg rounded-lg p-4 border border-slate-800">
        <h3 className="font-semibold mb-3 text-sm">Legend</h3>
        <div className="space-y-2 text-sm">
          <div className="flex items-center gap-2">
            <div className="w-4 h-4 rounded-full bg-blue-500"></div>
            <span className="text-slate-400">Skills</span>
          </div>
          <div className="flex items-center gap-2">
            <div className="w-4 h-4 rounded-full bg-cyan-500"></div>
            <span className="text-slate-400">Experience</span>
          </div>
          <div className="flex items-center gap-2">
            <div className="w-4 h-4 rounded-full bg-pink-500"></div>
            <span className="text-slate-400">Projects</span>
          </div>
        </div>
      </div>

      <canvas
        ref={canvasRef}
        width={800}
        height={600}
        className="absolute top-1/2 left-1/2 transform -translate-x-1/2 -translate-y-1/2"
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseUp}
        onWheel={handleWheel}
      />

      {selectedNode && (
        <div className="fixed inset-x-0 bottom-0 z-30 bg-slate-900/98 backdrop-blur-xl border-t border-slate-700 max-h-[70vh] overflow-y-auto">
          <div className="max-w-7xl mx-auto p-6">
            <div className="flex justify-between items-start mb-6">
              <div className="flex items-center gap-4">
                <div className="w-16 h-16 rounded-xl flex items-center justify-center" style={{ backgroundColor: selectedNode.color }}>
                  {selectedNode.category === 'Project' && <Award className="w-8 h-8" />}
                  {selectedNode.category === 'Experience' && <Briefcase className="w-8 h-8" />}
                  {['Language', 'Big Data', 'Streaming', 'Cloud', 'Database'].includes(selectedNode.category) && <Code className="w-8 h-8" />}
                </div>
                <div>
                  <h2 className="text-3xl font-bold mb-1">{selectedNode.name}</h2>
                  {selectedNode.company && <p className="text-xl text-blue-400">{selectedNode.company} • {selectedNode.period}</p>}
                  {selectedNode.proficiency && <p className="text-slate-400">{selectedNode.proficiency} • {selectedNode.yearsUsed} years</p>}
                </div>
              </div>
              <button
                onClick={() => setSelectedNode(null)}
                className="p-2 hover:bg-slate-800 rounded-lg transition-colors"
              >
                <X className="w-6 h-6" />
              </button>
            </div>

            {/* Tabs for different views */}
            <div className="flex gap-2 mb-6 border-b border-slate-800">
              {['overview', 'details', 'metrics'].map(view => (
                <button
                  key={view}
                  onClick={() => setDetailView(view)}
                  className={`px-4 py-2 capitalize transition-colors ${
                    detailView === view 
                      ? 'text-white border-b-2 border-blue-400' 
                      : 'text-slate-400 hover:text-white'
                  }`}
                >
                  {view}
                </button>
              ))}
            </div>

            {/* Overview Tab */}
            {detailView === 'overview' && (
              <div className="space-y-6">
                {/* For Skills */}
                {selectedNode.description && (
                  <div>
                    <p className="text-slate-300 text-lg leading-relaxed">{selectedNode.description}</p>
                  </div>
                )}

                {selectedNode.usedIn && (
                  <div>
                    <h3 className="text-sm font-semibold text-slate-400 mb-3">Used In</h3>
                    <div className="flex flex-wrap gap-2">
                      {selectedNode.usedIn.map(project => (
                        <span key={project} className="px-3 py-1 bg-blue-500/20 text-blue-300 rounded-full text-sm border border-blue-500/30">
                          {project}
                        </span>
                      ))}
                    </div>
                  </div>
                )}

                {(selectedNode.libraries || selectedNode.services || selectedNode.databases) && (
                  <div>
                    <h3 className="text-sm font-semibold text-slate-400 mb-3">
                      {selectedNode.libraries ? 'Libraries & Frameworks' : selectedNode.services ? 'AWS Services' : 'Databases'}
                    </h3>
                    <div className="flex flex-wrap gap-2">
                      {(selectedNode.libraries || selectedNode.services || selectedNode.databases)?.map(item => (
                        <span key={item} className="px-3 py-1 bg-slate-800 text-slate-300 rounded text-sm">
                          {item}
                        </span>
                      ))}
                    </div>
                  </div>
                )}

                {/* For Experience/Projects */}
                {selectedNode.overview && (
                  <div>
                    <p className="text-slate-300 text-lg leading-relaxed">{selectedNode.overview}</p>
                  </div>
                )}

                {selectedNode.businessImpact && (
                  <div className="bg-green-500/10 border border-green-500/30 rounded-lg p-4">
                    <h3 className="text-sm font-semibold text-green-400 mb-2 flex items-center gap-2">
                      <TrendingUp className="w-4 h-4" />
                      Business Impact
                    </h3>
                    <p className="text-green-200">{selectedNode.businessImpact}</p>
                  </div>
                )}

                {selectedNode.keyMetrics && (
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                    {selectedNode.keyMetrics.map((metric, i) => {
                      const Icon = getIcon(metric.icon);
                      return (
                        <div key={i} className="bg-slate-800/50 rounded-lg p-4 border border-slate-700">
                          <Icon className="w-5 h-5 text-blue-400 mb-2" />
                          <div className="text-2xl font-bold text-white mb-1">{metric.value}</div>
                          <div className="text-xs text-slate-400">{metric.label}</div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            )}

            {/* Details Tab */}
            {detailView === 'details' && (
              <div className="space-y-6">
                {selectedNode.achievements?.map((achievement, i) => (
                  <div key={i} className="bg-slate-800/50 rounded-xl p-6 border border-slate-700">
                    <h3 className="text-xl font-bold text-white mb-3">{achievement.title}</h3>
                    <p className="text-slate-300 mb-3">{achievement.description}</p>
                    
                    <div className="bg-blue-500/10 border border-blue-500/30 rounded-lg p-3 mb-4">
                      <p className="text-blue-200 text-sm"><strong>Impact:</strong> {achievement.impact}</p>
                    </div>

                    <div className="flex flex-wrap gap-2 mb-4">
                      {achievement.tech?.map(tech => (
                        <span key={tech} className="px-3 py-1 bg-slate-700 text-slate-300 rounded-full text-sm">
                          {tech}
                        </span>
                      ))}
                    </div>

                    {achievement.metrics && (
                      <div className="grid grid-cols-3 gap-3">
                        {achievement.metrics.map((metric, j) => (
                          <div key={j} className="bg-slate-900/50 rounded p-3 text-center">
                            <div className="text-green-400 text-sm">{metric}</div>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                ))}

                {selectedNode.technicalHighlights && (
                  <div>
                    <h3 className="text-lg font-semibold text-white mb-4">Technical Highlights</h3>
                    <ul className="space-y-3">
                      {selectedNode.technicalHighlights.map((highlight, i) => (
                        <li key={i} className="flex items-start gap-3 text-slate-300">
                          <span className="text-blue-400 mt-1">▹</span>
                          <span>{highlight}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                {selectedNode.challenges && (
                  <div className="grid md:grid-cols-2 gap-6">
                    <div>
                      <h3 className="text-lg font-semibold text-orange-400 mb-4">Challenges</h3>
                      <ul className="space-y-2">
                        {selectedNode.challenges.map((challenge, i) => (
                          <li key={i} className="flex items-start gap-2 text-slate-300 text-sm">
                            <span className="text-orange-400">•</span>
                            <span>{challenge}</span>
                          </li>
                        ))}
                      </ul>
                    </div>
                    <div>
                      <h3 className="text-lg font-semibold text-green-400 mb-4">Solutions</h3>
                      <ul className="space-y-2">
                        {selectedNode.solutions.map((solution, i) => (
                          <li key={i} className="flex items-start gap-2 text-slate-300 text-sm">
                            <span className="text-green-400">•</span>
                            <span>{solution}</span>
                          </li>
                        ))}
                      </ul>
                    </div>
                  </div>
                )}

                {selectedNode.responsibilities && (
                  <div>
                    <h3 className="text-lg font-semibold text-white mb-4">Responsibilities</h3>
                    <ul className="space-y-2">
                      {selectedNode.responsibilities.map((resp, i) => (
                        <li key={i} className="flex items-start gap-3 text-slate-300">
                          <span className="text-cyan-400">▹</span>
                          <span>{resp}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                {selectedNode.technologies && (
                  <div>
                    <h3 className="text-sm font-semibold text-slate-400 mb-3">Technology Stack</h3>
                    <div className="flex flex-wrap gap-2">
                      {selectedNode.technologies.map(tech => (
                        <span key={tech} className="px-3 py-1 bg-slate-800 text-slate-300 rounded text-sm">
                          {tech}
                        </span>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* Metrics Tab */}
            {detailView === 'metrics' && selectedNode.metrics && (
              <div className="space-y-8">
                {Object.entries(selectedNode.metrics).map(([category, items]) => (
                  <div key={category}>
                    <h3 className="text-xl font-semibold text-white mb-4 capitalize">{category} Metrics</h3>
                    <div className="grid md:grid-cols-3 gap-4">
                      {items.map((item, i) => (
                        <div key={i} className="bg-slate-800/50 rounded-lg p-5 border border-slate-700">
                          <div className="text-sm text-slate-400 mb-2">{item.label}</div>
                          <div className="text-2xl font-bold text-white">{item.value}</div>
                        </div>
                      ))}
                    </div>
                  </div>
                ))}

                {selectedNode.links && (
                  <div>
                    <h3 className="text-lg font-semibold text-white mb-4">Resources</h3>
                    <div className="flex gap-3">
                      {selectedNode.links.map((link, i) => (
                        <a
                          key={i}
                          href={link.url}
                          className="flex items-center gap-2 px-4 py-2 bg-blue-600 hover:bg-blue-700 rounded-lg transition-colors"
                        >
                          <ExternalLink className="w-4 h-4" />
                          {link.label}
                        </a>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
              