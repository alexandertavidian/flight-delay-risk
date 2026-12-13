"""Run the whole pipeline end to end: warehouse -> analysis -> model -> dashboard."""
import analysis
import dashboard
import model
import warehouse

if __name__ == "__main__":
    warehouse.main()
    analysis.main()
    model.main()
    dashboard.main()
