import logging
import os

import agent


def main():
    log_level = os.getenv("SOCIALRAG_LOG_LEVEL", "INFO").upper()
    if log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        print(f"Invalid SOCIALRAG_LOG_LEVEL={log_level!r}; using INFO")
        log_level = "INFO"
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    agent.logger.setLevel(log_level)
    try:
        agent.init_agent()
        while True:
            try:
                question = input("\nAsk: ")
            except EOFError:
                break
            if question.strip().lower() in ("exit", "quit"):
                break
            print(agent.ask(question))
    except KeyboardInterrupt:
        print("\nGoodbye.")
    except ValueError as error:
        print(str(error))
    except Exception:
        agent.logger.exception("Application startup or interactive session failed")
        print("The application could not continue. See the log for details.")
    finally:
        try:
            agent.close_agent()
        except Exception:
            agent.logger.exception("Could not close application clients")


if __name__ == "__main__":
    main()
