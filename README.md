                        Student message
                                |
                        ORCHESTRATOR 
                  /                     \
        ADVISOR AGENT                    ASSESSOR AGENT
   "answer & guide the student"       "grade the student's code"
        |            |                     |            |
   SQL tool       RAG tool            REPL tool     Pydantic grader
 (learner DB)   (curriculum docs)   (runs the code)  (score/feedback)