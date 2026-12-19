        arr_m_pi = np.array([fit_result[i]['m_pi'].mean for i in range(len(fit_result))])
        m_pi = gv.gvar(np.mean(arr_m_pi),err_factor*np.std(arr_m_pi))

        arr_m_q = np.array([fit_result[i]['m_q'].mean for i in range(len(fit_result))])
        m_q = gv.gvar(np.mean(arr_m_q),err_factor*np.std(arr_m_q))

        arr_zwp = np.array([fit_result[i]['zwp'].mean for i in range(len(fit_result))])
        zwp = gv.gvar(np.mean(arr_zwp),err_factor*np.std(arr_zwp))

        arr_f_pi = np.array([fit_result[i]['f_pi'].mean for i in range(len(fit_result))])
        f_pi = gv.gvar(np.mean(arr_f_pi),err_factor*np.std(arr_f_pi))

        arr_E1 = np.array([fit_result[i]['E1'].mean for i in range(len(fit_result))])
        E1 = gv.gvar(np.mean(arr_E1),err_factor*np.std(arr_E1))

        arr_c1 = np.array([fit_result[i]['c1'].mean for i in range(len(fit_result))])
        c1 = gv.gvar(np.mean(arr_c1),err_factor*np.std(arr_c1))

        arr_b1 = np.array([fit_result[i]['b1'].mean for i in range(len(fit_result))])
        b1 = gv.gvar(np.mean(arr_b1),err_factor*np.std(arr_b1))

        arr_b2 = np.array([fit_result[i]['b2'].mean for i in range(len(fit_result))])
        b2 = gv.gvar(np.mean(arr_b2),err_factor*np.std(arr_b2))

        arr_chi2 = np.array([fit_result[i]['chi2'] for i in range(len(fit_result))])
        chi2 = gv.gvar(np.mean(arr_chi2),((len(fit_result))/(len(fit_result)-1))**(1/2)*np.std(arr_chi2))