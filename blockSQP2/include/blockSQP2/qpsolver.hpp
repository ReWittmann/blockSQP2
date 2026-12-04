/*
 * blockSQP2 -- A structure-exploiting nonlinear programming solver based
 *              on blockSQP by Dennis Janka.
 * Copyright (C) 2025 by Reinhold Wittmann <reinhold.wittmann@ovgu.de>
 * 
 * Licensed under the zlib license. See LICENSE for more details.
 */

/**
 * \file blocksqp_qpsolver.hpp
 * \author Reinhold Wittmann
 * \date 2023-2025
 *
 *  Declaration of abstract interface base classes and subclasses
 *  for calling quadratic program solvers
 *  
 */

#ifndef BLOCKSQP2_QPSOLVER_HPP
#define BLOCKSQP2_QPSOLVER_HPP


#include <blockSQP2/matrix.hpp>
#include <blockSQP2/options.hpp>
#include <blockSQP2/problemspec.hpp>
#include <blockSQP2/condensing.hpp>
#include <blockSQP2/iterate.hpp>
#include <blockSQP2/load_mumps.hpp>
#include <blockSQP2/task.hpp>
#include <memory>
#include <thread>
#include <future>
#include <chrono>
using namespace std::chrono;

#ifdef QPSOLVER_QPOASES
    #include "qpOASES.hpp"
#endif

#ifdef QPSOLVER_GUROBI
    #include "gurobi_c++.h"
#endif

#ifdef QPSOLVER_QPALM
    #define QPALM_TIMING
    #include <qpalm.hpp>
    #include <vector>
#endif

namespace blockSQP2{

enum class QPresults{
    undef = -1,
    success,
    time_it_limit_reached,
    indef_unbounded,
    infeasible,
    other_error
};
std::string to_string(QPresults qpres);
std::ostream& operator<<(std::ostream& os, QPresults qpres);

enum class TimeLimitTypes{
    standard = 0,
    past_avg = 1,
    custom = 2
};


//Solver base class for quadratic programs of the form

//////////////////////////////
// min_x 0.5x^T H x + x^T h //
// s.t.					    //
//	   lb_A <= A*x <= ub_A  //
//	   lb_x <=  x  <= ub_x  //
//////////////////////////////

class BasicQPsolver{
    public:
    BasicThreadHandler *threads;
    bool threads_own;
    
    BasicQPsolver();
    virtual ~BasicQPsolver();
    
    virtual void set_lin(const Matrix &grad_obj) = 0;
    virtual void set_hess(SymMatrix *const hess, bool pos_def = false) = 0;
    virtual void set_constr(const Matrix &constr_jac); // At least one set_constr method must be implemented.
    virtual void set_constr(double *const jac_nz, int *const jac_row, int *const jac_colind);
    virtual void set_bounds(const Matrix &lb_x, const Matrix &ub_x, const Matrix &lb_A, const Matrix &ub_A) = 0;
    
    inline void set_constr(Sparse_Matrix &constr_jac){set_constr(constr_jac.nz.get(), constr_jac.row.get(), constr_jac.colind.get());}
    
    virtual void set_timeLimit(TimeLimitTypes limitType, double custom_limit_secs = -1.0) = 0;
    virtual void set_use_hotstart(bool use_hom) = 0;
    
    virtual void set_threadHandler(BasicThreadHandler *arg_threads, bool arg_threads_own = false);
    inline void set_threadHandler(std::unique_ptr<BasicThreadHandler> arg_threads){set_threadHandler(arg_threads.release(), true);}
    
    //Set QP/active set of which to hotstart from. QP solver dependent, no effect by default, very important for qpOASES
    virtual void set_hotstart_point(BasicQPsolver *hot_QP);
    virtual void set_reg(double arg) = 0;              // Set regularization factor for the current Hessian
    virtual void set_reg_indices(int *arg_regInd, int arg_l, bool regInd_own = false) = 0;
    inline void set_reg_indices(std::unique_ptr<int[]> arg_regInd, int arg_regInd_l){set_reg_indices(arg_regInd.release(), arg_regInd_l, true);}
    virtual double get_reg() = 0;
    
    //Statistics
    virtual int get_QP_it() = 0;
    virtual double get_solutionTime() = 0;
    
    //Solve the QP and write the primal/dual result in deltaXi/lambdaQP.
    //IMPORTANT: deltaXi and lambdaQP have to remain unchanged if the QP solution fails.
    virtual QPresults solve(Matrix &deltaXi, Matrix &lambdaQP) = 0;
    //Overload for calling with a jthread.
    //virtual int solve(std::stop_token stopRequest, bool *hasFinished, Matrix &deltaXi, Matrix &lambdaQP);
    virtual void solve(std::stop_token stopRequest, std::promise<QPresults> QP_result, Matrix &deltaXi, Matrix &lambdaQP);
};


// Solver base class with some utilities
class QPsolver : public BasicQPsolver{
    public:
    int nVar;
    int nCon;
    int nHess;

    const QPsolver_options *Qparam;
    
    //Store the solution time of the last 10 successful QPs,
    //use it to limit the solution time of future QPs
    double solution_durations[10];
    int dur_pos, dur_count;
    double QPtime_avg;
    
    
    //Solution time options
    double default_time_limit, custom_time_limit;
    //0: 2.5*average of past 10, 1: default_time_limit, 2: custom_time_limit
    TimeLimitTypes timeLimitType;
    
    //Set by set_hess
    bool convex_QP;
    
    double regF;        //Regularization factor
    double convex_regF; //Regularization factor for convex QPs
    
    std::unique_ptr<int[]> regInd; //Indices of Hessian diagonal to which regularization should be applied, applied to all if nullptr
    int regInd_l;
    
    //One time QP solving options (reset if a QP solve is successful)
    //bool record_time;
    bool skip_timeRecord;
    bool use_hotstart;
    
	//Arguments: Number of QP variables, number of linear constraints, options
    QPsolver(int n_QP_var, int n_QP_con, int n_QP_hessblocks, const QPsolver_options *QPopts);
    virtual ~QPsolver();
    
    //Time recording utility shared by all QP solvers
    void record_time(double solTime);
    void reset_timeRecord();
    
    virtual void set_timeLimit(TimeLimitTypes limitType, double custom_limit_secs = -1.0);
    virtual void set_use_hotstart(bool use_hom);
    virtual void set_reg_indices(int *arg_regInd, int arg_regInd_l, bool regInd_own = false);
    virtual double get_reg();
    
    //Statistics
    virtual int get_QP_it();
    virtual double get_solutionTime();
};


class BasicCQPsolver : public BasicQPsolver{
    public:
    BasicQPsolver *inner_QPsol;
    Condenser *condenser;
    bool QPsol_own;
    bool condenser_own;
    
    Matrix xi_cond, lambda_cond;
    
    double regF;
    bool reg_updated;
    
    bool h_cond_updated, hess_cond_updated, A_cond_updated, bounds_cond_updated;
    
    
    std::unique_ptr<Matrix[]> corrections;
    std::unique_ptr<Matrix[]> SOC_corretions;
    Matrix h_corr, lb_A_corr, ub_A_corr;
    
    BasicCQPsolver(BasicQPsolver *arg_CQPsol, Condenser *arg_cond, bool arg_QPsol_own, bool arg_cond_own);
    virtual ~BasicCQPsolver();
    
    virtual void set_timeLimit(TimeLimitTypes limitType, double custom_limit_secs = -1.0);
    virtual void set_use_hotstart(bool use_hom);
    
    virtual void set_hotstart_point(BasicQPsolver *hot_QP);
    virtual void set_hotstart_point(BasicCQPsolver *hot_QP);
    virtual void set_reg(double arg);
    // Filter out all variables indices eliminated by condensing, then set remaining indices of inner_QPsol
    virtual void set_reg_indices(int *arg_regInd, int arg_l, bool regInd_own = false);
    virtual double get_reg();
    
    virtual void set_cond_update_flags(bool up_h, bool up_hess, bool up_A, bool up_bounds);
    
    virtual void set_threadHandler(BasicThreadHandler *arg_threads, bool arg_threads_own);
    
    virtual void invoke_condensing() = 0;
    virtual void setup_inner_QPsol(Matrix &deltaXi, Matrix &lambdaQP) = 0;
    virtual QPresults solve(Matrix &deltaXi, Matrix &lambdaQP);
    virtual void solve(std::stop_token stopRequest, std::promise<QPresults> QP_result, Matrix &deltaXi, Matrix &lambdaQP);
    
    //Statistics
    virtual int get_QP_it();
    virtual double get_solutionTime();
    
    virtual QPresults bound_correction(const Matrix &xi, const Matrix &lb_var, const Matrix &ub_var, Matrix &deltaXi_corr, Matrix &lambdaQP_corr) = 0;
    virtual QPresults correction_solve(Matrix &deltaXi, Matrix &lambdaQP) = 0;
};

class SharedCQPsolver;

//QP solver with condensing step.
//Requires BasicQPsolver instantiated for the condensed QPs of size cond->num_cons, cond->num_vars, ...
class CQPsolver : public BasicCQPsolver{
    public:
    // BasicQPsolver *inner_QPsol;
    // Condenser *condenser;
    // bool QPsol_own;
    // bool condenser_own;
    
    Matrix h_qp;
    std::unique_ptr<SymMatrix[]> hess_qp;
    Sparse_Matrix sparse_A_qp;
    Matrix lb_x, ub_x, lb_A, ub_A;
    
    Matrix h_cond;
    std::unique_ptr<SymMatrix[]> hess_cond;
    Sparse_Matrix sparse_A_cond;
    Matrix lb_x_cond, ub_x_cond, lb_A_cond, ub_A_cond;
    
    bool convex_QP;
    // Matrix xi_cond, lambda_cond;
    
    //Flags indicating which data was updated, may avoid unnecessary work
    bool h_updated, hess_updated, A_updated, bounds_updated;
    
    //Function to update cond_*_updated.
    // bool h_cond_updated, hess_cond_updated, A_cond_updated, bounds_cond_updated;
    
    // double regF;
    // bool reg_updated;
    
    std::vector<SharedCQPsolver*> shared_CQPsols;
    
    CQPsolver(BasicQPsolver *arg_inner_QPsol, Condenser *arg_cond, bool arg_QPsol_own, bool arg_cond_own);
    virtual ~CQPsolver();
    
    virtual void set_lin(const Matrix &grad_obj);
    virtual void set_hess(SymMatrix *const hess, bool pos_def = false);
    virtual void set_constr(const Matrix &constr_jac);
    virtual void set_constr(double *const jac_nz, int *const jac_row, int *const jac_colind);
    virtual void set_bounds(const Matrix &lb_x, const Matrix &ub_x, const Matrix &lb_A, const Matrix &ub_A);
    
    // void invoke_condensing();
    //Solve the QP and write the primal/dual result in deltaXi/lambdaQP.
    //IMPORTANT: deltaXi and lambdaQP have to remain unchanged if the QP solution fails.
    void cond_update_notify(bool up_h, bool up_hess, bool up_A, bool up_bounds);
    void invoke_condensing();
    void setup_inner_QPsol(Matrix &deltaXi, Matrix &lambdaQP);
    // virtual QPresults solve(Matrix &deltaXi, Matrix &lambdaQP);
    // virtual void solve(std::stop_token stopRequest, std::promise<QPresults> QP_result, Matrix &deltaXi, Matrix &lambdaQP);
    
    // virtual void set_timeLimit(TimeLimitTypes limitType, double custom_limit_secs = -1.0);
    // void set_use_hotstart(bool use_hom);
    
    // void set_hotstart_point(BasicQPsolver *hot_QP);
    // void set_hotstart_point(CQPsolver *hot_QP);
    // void set_reg(double arg);
    // double get_reg();
    
    // //Statistics
    // virtual int get_QP_it();
    // virtual double get_solutionTime();
    
    void add_shared(SharedCQPsolver *arg_shared);
    void remove_shared(SharedCQPsolver *arg_shared);
    
    QPresults bound_correction(const Matrix &xi, const Matrix &lb_var, const Matrix &ub_var, Matrix &deltaXi_corr, Matrix &lambdaQP_corr);
    QPresults correction_solve(Matrix &deltaXi, Matrix &lambdaQP);
    //int SOC_bound_correction(const Matrix &xi, const Matrix &lb_var, const Matrix &ub_var, Matrix &deltaXi_corr, Matrix &lambdaQP_corr);    
};

//CQPsolver using the condenser of another CQPsolver. This is possible because regularizing a condensed Hessian does not require data changes in the condenser.
class SharedCQPsolver : public BasicCQPsolver{
    public:
    CQPsolver *CQPsol;
    
    SharedCQPsolver(CQPsolver *CQPsol, BasicQPsolver *arg_inner_QPsol, bool arg_QPsol_own);
    virtual ~SharedCQPsolver();
    
    virtual void set_lin(const Matrix &grad_obj);
    virtual void set_hess(SymMatrix *const hess, bool pos_def = false);
    virtual void set_constr(const Matrix &constr_jac);
    virtual void set_constr(double *const jac_nz, int *const jac_row, int *const jac_colind);
    virtual void set_bounds(const Matrix &lb_x, const Matrix &ub_x, const Matrix &lb_A, const Matrix &ub_A);
    
    void invoke_condensing();
    void setup_inner_QPsol(Matrix &deltaXi, Matrix &lambdaQP);
    
    // virtual QPresults solve(Matrix &deltaXi, Matrix &lambdaQP);
    // virtual void solve(std::stop_token stopRequest, std::promise<QPresults> QP_result, Matrix &deltaXi, Matrix &lambdaQP);
    QPresults bound_correction(const Matrix &xi, const Matrix &lb_var, const Matrix &ub_var, Matrix &deltaXi_corr, Matrix &lambdaQP_corr);
    QPresults correction_solve(Matrix &deltaXi, Matrix &lambdaQP);
};


//Helper factory to create QPsolver with given SQPoptions. This assumes opts->OptionsConsistency has already been called to check for inconsistent options.
//Preprocessor conditions for linked QP solvers are handled here.
BasicQPsolver *create_QPsolver(int nVarQP, int nConQP, int nHessQP, int *blockIdx, const QPsolver_options *Qparam, int par_ind = -1);

BasicQPsolver *create_QPsolver(const Problemspec *prob, const SQPiterate *vars, const QPsolver_options *Qparam);
inline BasicQPsolver *create_QPsolver(const Problemspec *prob, const SQPiterate *vars, const SQPoptions *param){
    return create_QPsolver(prob, vars, param->qpsol_options);
}

//Create N_QP QPsolver instances for parallel solution of QPs. If N_QP is left at -1 it infers N_QP as param->max_conv_QPs + 1
std::unique_ptr<std::unique_ptr<BasicQPsolver>[]> create_QPsolvers_par(const Problemspec *prob, const SQPiterate *vars, const SQPoptions *param, int N_QP = -1);
std::unique_ptr<std::unique_ptr<BasicQPsolver>[]> create_QPsolvers_par_cond(const Problemspec *prob, const SQPiterate *vars, const SQPoptions *param, int N_QP = -1);


//QP solver implementations
#ifdef QPSOLVER_QPOASES
    class qpOASES_solver : public QPsolver{
        public:
        qpOASES::Options opts;
        bool sparseMatrices;
        
        std::unique_ptr<qpOASES::SQProblem> qp;
        std::unique_ptr<qpOASES::SQProblem> qpSave;
        std::unique_ptr<qpOASES::SQProblem> qpCheck; 
        
        std::unique_ptr<qpOASES::Matrix> A_qp;
        
        std::unique_ptr<qpOASES::SymmetricMatrix> H_qp;
        
        std::unique_ptr<double[]> h_qp;                                       // linear term in objective
        std::unique_ptr<double[]> A_qp_nz;
        std::unique_ptr<int[]> A_qp_row;
        std::unique_ptr<int[]> A_qp_colind; 
        
        std::unique_ptr<double[]> lb, ub, lbA, ubA;         // bounds for QP variables, bounds for linearized constraints
        
        Matrix jacT;                                        // transpose of the dense constraint jacobian
        
        std::unique_ptr<double[]> hess_nz;
        std::unique_ptr<int[]> hess_row, hess_colind, hess_loind; //Copy of sparse constraint Jacobian
        
        bool matrices_changed;
        
        int QP_it;
        
        qpOASES_solver(int n_QP_var, int n_QP_con, int n_QP_hessblocks, int *blockIdx, const QPsolver_options *QPopts);
        
        //Passthrough to QPsolver constructor
        qpOASES_solver(int n_QP_var, int n_QP_con, int n_QP_hessblocks, const QPsolver_options *QPopts);
        void init_QP_common(int *blockIdx); //Initialize data that is independent of QP type (dense/sparse/schur)
        
        void set_lin(const Matrix &grad_obj);
        void set_hess(SymMatrix *const hess, bool pos_def = false);
        void set_constr(const Matrix &constr_jac);
        void set_constr(double *const jac_nz, int *const jac_row, int *const jac_colind);
        void set_bounds(const Matrix &lb_x, const Matrix &ub_x, const Matrix &lb_A, const Matrix &ub_A);
        
        void set_hotstart_point(BasicQPsolver *hot_QP);
        void set_hotstart_point(qpOASES_solver *hot_QP);
        
        virtual void set_reg(double arg);
        
        QPresults solve(Matrix &deltaXi, Matrix &lambdaQP);
        //int solve(std::stop_token stopRequest, bool *hasFinished, int *result, Matrix &deltaXi, Matrix &lambdaQP);
        void solve(std::stop_token stopRequest, std::promise<QPresults> QP_result, Matrix &deltaXi, Matrix &lambdaQP);
        int get_QP_it();
    };
    
    
    //For using qpOASES with MUMPS. Mumps is meant to be loaded by the caller several times,
    //such that the loaded module handles are thread safe (MUMPS by default isn't),
    //(e.g. via dlmopen on linux, loading different copies of the module on windows etc.).
    //Then, a pointer to the dmumps_c single-interface function of MUMPS must be passed
    //Different instances of this class will then be threadsafe between each other.
    //See src/ext/dmumps_c_cyn.cpp and blocksqp_load_mumps.hpp/cpp
    #ifdef SOLVER_MUMPS
        class qpOASES_MUMPS_solver : public qpOASES_solver{
            public:
            qpOASES_MUMPS_solver(int n_QP_var, int n_QP_con, int n_QP_hessblocks, int *blockIdx, const QPsolver_options *QPopts, void *fptr_dmumps_c);
        };
    #endif
#endif



#ifdef QPSOLVER_GUROBI
    class gurobi_solver : public QPsolver{
    public:
        GRBEnv *env;
        GRBModel *model;
        GRBVar* QP_vars;
        
        GRBConstr* QP_cons_lb;
        GRBConstr* QP_cons_ub;

        GRBLinExpr obj_lin;
        GRBQuadExpr obj_quad;


        gurobi_solver(int n_QP_var, int n_QP_con, int n_QP_hessblocks, QPsolver_options *QPopts);
        ~gurobi_solver();
        
        void set_reg(double arg);
        
        void set_lin(const Matrix &grad_obj);
        void set_hess(SymMatrix *const hess, bool pos_def = false);
        void set_constr(const Matrix &constr_jac);
        void set_constr(double *const jac_nz, int *const jac_row, int *const jac_colind);
        void set_bounds(const Matrix &lb_x, const Matrix &ub_x, const Matrix &lb_A, const Matrix &ub_A);
        
        QP_result solve(Matrix &deltaXi, Matrix &lambdaQP);

        int get_QP_it();
        //double get_solutionTime();
    };
#endif

#ifdef QPSOLVER_QPALM
    class qpalm_solver : public QPsolver{
    public:
        qpalm::Data data;
        qpalm::sparse_mat_t Q;
        qpalm::vec_t q;
        qpalm::sparse_mat_t A;
        qpalm::vec_t lb;
        qpalm::vec_t ub;
        qpalm::Settings settings;
        std::vector<qpalm::triplet_t> triplets;
        qpalm::Info info;

        qpalm_solver(int n_QP_var, int n_QP_con, int n_QP_hessblocks, QPsolver_options *QPopts);
        ~qpalm_solver();
        
        void set_reg(double arg);
        
        void set_lin(const Matrix &grad_obj);
        void set_hess(SymMatrix *const hess, bool pos_def = false);
        void set_constr(const Matrix &constr_jac);
        void set_constr(double *const jac_nz, int *const jac_row, int *const jac_colind);
        void set_bounds(const Matrix &lb_x, const Matrix &ub_x, const Matrix &lb_A, const Matrix &ub_A);

        QP_result solve(Matrix &deltaXi, Matrix &lambdaQP);

        int get_QP_it();
    };
#endif


} // namespace blockSQP2


#endif
