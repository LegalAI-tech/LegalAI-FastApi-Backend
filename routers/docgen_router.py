from fastapi import APIRouter, HTTPException, status, Path as FastAPIPath
from pydantic import BaseModel, Field
import typing as t
import re

from services.docgen_service import (
    generate_document, 
    jinja_env,
    get_available_templates,
    get_template_variables
)
from utils.logger import logger

router = APIRouter()

# ============================================================================
# PYDANTIC MODELS
# ============================================================================

class DocGenRequest(BaseModel):
    """Request body for document generation."""
    template_name: str = Field(..., description="Template filename", examples=["legal_notice.j2"])
    data: t.Dict[str, t.Any] = Field(..., description="Template data")

class DocGenResponse(BaseModel):
    """Response with generated document."""
    document_content: str
    template_used: str
    fields_populated: int
    ai_generated_fields: t.List[str] = []

class TemplateListResponse(BaseModel):
    """List of available templates."""
    available_templates: t.List[str]
    total_count: int

class FieldSchema(BaseModel):
    """Schema for a template field."""
    name: str
    required: bool = True
    field_type: str = "text"
    description: str = ""
    placeholder: str = ""

class TemplateSchemaResponse(BaseModel):
    """Template field requirements."""
    template_name: str
    required_fields: t.List[FieldSchema]
    total_fields: int
    supports_auto_generation: bool = False

class TemplateInfo(BaseModel):
    """Template metadata."""
    name: str
    display_name: str
    description: str
    category: str
    icon: str = "📄"

class TemplateDetailResponse(BaseModel):
    """Complete template information."""
    template_info: TemplateInfo
    schema: TemplateSchemaResponse

# ============================================================================
# TEMPLATE METADATA - 14 LAWYER-FOCUSED TEMPLATES
# ============================================================================

TEMPLATE_METADATA = {
    # Court Documents (5 templates)
    'affidavit.j2': {
        'display_name': 'Affidavit',
        'description': 'Sworn statement of facts for court proceedings or official purposes',
        'category': 'Court Documents',
        'icon': '📜'
    },
    'vakalatnama.j2': {
        'display_name': 'Vakalatnama',
        'description': 'Power of attorney to advocate for legal representation in court',
        'category': 'Court Documents',
        'icon': '⚖️'
    },
    'written_statement.j2': {
        'display_name': 'Written Statement',
        'description': 'Defendant\'s reply to plaintiff\'s claims under Order VIII Rule 1 CPC',
        'category': 'Court Documents',
        'icon': '📋'
    },
    'bail_application.j2': {
        'display_name': 'Bail Application',
        'description': 'Application for anticipatory/regular bail under CrPC',
        'category': 'Court Documents',
        'icon': '🔓'
    },
    'writ_petition.j2': {
        'display_name': 'Writ Petition',
        'description': 'Constitutional remedy under Article 32/226 for fundamental rights violation',
        'category': 'Court Documents',
        'icon': '⚖️'
    },
    
    # Legal Notices (4 templates)
    'legal_notice.j2': {
        'display_name': 'Legal Notice - General',
        'description': 'Formal legal notice for breach of contract, payment defaults, or disputes',
        'category': 'Legal Notices',
        'icon': '📨'
    },
    'cheque_bounce_notice.j2': {
        'display_name': 'Cheque Bounce Notice (Section 138)',
        'description': 'Statutory notice under Section 138 of Negotiable Instruments Act',
        'category': 'Legal Notices',
        'icon': '💳'
    },
    'defamation_notice.j2': {
        'display_name': 'Defamation Notice',
        'description': 'Legal notice for defamation under Sections 499-500 IPC and civil law',
        'category': 'Legal Notices',
        'icon': '🗣️'
    },
    'consumer_complaint_notice.j2': {
        'display_name': 'Consumer Complaint Notice',
        'description': 'Pre-complaint notice under Consumer Protection Act, 2019',
        'category': 'Legal Notices',
        'icon': '🛡️'
    },
    
    # Legal Agreements (5 templates)
    'settlement_deed.j2': {
        'display_name': 'Settlement Agreement / Compromise Deed',
        'description': 'Legally binding settlement agreement for dispute resolution',
        'category': 'Legal Agreements',
        'icon': '🤝'
    },
    'power_of_attorney.j2': {
        'display_name': 'Power of Attorney',
        'description': 'Authorization to act on behalf for legal/financial matters',
        'category': 'Legal Agreements',
        'icon': '📝'
    },
    'contract_agreement.j2': {
        'display_name': 'Contract Agreement',
        'description': 'General contract agreement between parties (requires lawyer review)',
        'category': 'Legal Agreements',
        'icon': '📑'
    },
    'loan_agreement.j2': {
        'display_name': 'Loan Agreement',
        'description': 'Loan agreement with repayment terms (requires lawyer review)',
        'category': 'Legal Agreements',
        'icon': '💰'
    },
    'rent_agreement.j2': {
        'display_name': 'Rental/Lease Agreement',
        'description': 'Rental agreement for property (requires lawyer review)',
        'category': 'Legal Agreements',
        'icon': '🏠'
    },
}

# ============================================================================
# COMPREHENSIVE FIELD TYPE INFERENCE - ALL 14 TEMPLATES COVERED
# ============================================================================

def infer_field_metadata(field_name: str) -> t.Dict[str, t.Any]:
    """
    Infer field type, description, and placeholder from field name.
    Covers all fields from 14 legal document templates.
    """
    field_lower = field_name.lower()
    
    # ========== EXACT MATCH PATTERNS ==========
    exact_patterns = {
        # Dates
        'date': ('date', 'Date', 'YYYY-MM-DD'),
        'dob': ('date', 'Date of Birth', 'YYYY-MM-DD'),
        'agreement_date': ('date', 'Agreement Date', 'YYYY-MM-DD'),
        'verification_date': ('date', 'Verification Date', 'YYYY-MM-DD'),
        'filing_date': ('date', 'Filing Date', 'YYYY-MM-DD'),
        'notice_date': ('date', 'Notice Date', 'YYYY-MM-DD'),
        'execution_date': ('date', 'Execution Date', 'YYYY-MM-DD'),
        'disbursement_date': ('date', 'Disbursement Date', 'YYYY-MM-DD'),
        'lease_start_date': ('date', 'Lease Start Date', 'YYYY-MM-DD'),
        'lease_end_date': ('date', 'Lease End Date', 'YYYY-MM-DD'),
        'commencement_date': ('date', 'Commencement Date', 'YYYY-MM-DD'),
        'termination_date': ('date', 'Termination Date', 'YYYY-MM-DD'),
        'arrest_date': ('date', 'Arrest Date', 'YYYY-MM-DD'),
        'fir_date': ('date', 'FIR Date', 'YYYY-MM-DD'),
        'cheque_date': ('date', 'Cheque Date', 'YYYY-MM-DD'),
        'dishonour_date': ('date', 'Dishonour Date', 'YYYY-MM-DD'),
        'presentation_date': ('date', 'Presentation Date', 'YYYY-MM-DD'),
        'defamation_date': ('date', 'Defamation Date', 'YYYY-MM-DD'),
        'transaction_date': ('date', 'Transaction Date', 'YYYY-MM-DD'),
        'impugned_order_date': ('date', 'Impugned Order Date', 'YYYY-MM-DD'),
        'notarization_date': ('date', 'Notarization Date', 'YYYY-MM-DD'),
        
        # Contact
        'email': ('email', 'Email Address', 'example@email.com'),
        'phone': ('tel', 'Phone Number', '+91-XXXXXXXXXX'),
        'mobile': ('tel', 'Mobile Number', '+91-XXXXXXXXXX'),
        'contact': ('tel', 'Contact Number', '+91-XXXXXXXXXX'),
        'advocate_contact': ('tel', 'Advocate Contact', '+91-XXXXXXXXXX'),
        'advocate_email': ('email', 'Advocate Email', 'advocate@example.com'),
        'client_email': ('email', 'Client Email', 'client@example.com'),
        'complainant_email': ('email', 'Complainant Email', 'complainant@example.com'),
        'defamer_email': ('email', 'Defamer Email', 'defamer@example.com'),
        
        # Numbers
        'age': ('number', 'Age (years)', '30'),
        'amount': ('number', 'Amount (₹)', '10000'),
        'pincode': ('number', 'PIN Code', '110001'),
        'year': ('number', 'Year', '2025'),
        'petition_year': ('number', 'Petition Year', '2025'),
        'case_year': ('number', 'Case Year', '2025'),
        'monthly_rent': ('number', 'Monthly Rent (₹)', '15000'),
        'security_deposit': ('number', 'Security Deposit (₹)', '30000'),
        'loan_amount': ('number', 'Loan Amount (₹)', '100000'),
        'cheque_amount': ('number', 'Cheque Amount (₹)', '50000'),
        'settlement_amount': ('number', 'Settlement Amount (₹)', '100000'),
        'compensation_amount': ('number', 'Compensation Amount (₹)', '50000'),
        'bail_amount': ('number', 'Bail Amount (₹)', '50000'),
        'interest_rate_percentage': ('number', 'Interest Rate (%)', '12'),
        'penal_interest_rate': ('number', 'Penal Interest Rate (%)', '18'),
        'number_of_installments': ('number', 'Number of Installments', '12'),
        'number_of_sureties': ('number', 'Number of Sureties', '2'),
        'lease_period_months': ('number', 'Lease Period (months)', '11'),
        'termination_notice_months': ('number', 'Termination Notice (months)', '2'),
        'days_in_custody': ('number', 'Days in Custody', '30'),
        'grace_period_days': ('number', 'Grace Period (days)', '7'),
        'resolution_period_days': ('number', 'Resolution Period (days)', '15'),
        
        # Text fields - Identifiers
        'enrollment_no': ('text', 'Enrollment Number', 'D/12345/2020'),
        'advocate_enrollment_no': ('text', 'Advocate Enrollment No', 'D/12345/2020'),
        'case_number': ('text', 'Case Number', '123/2025'),
        'suit_number': ('text', 'Suit Number', '456/2025'),
        'fir_number': ('text', 'FIR Number', '123/2025'),
        'cheque_number': ('text', 'Cheque Number', '123456'),
        'reference_number': ('text', 'Reference Number', 'REF/2025/001'),
        'invoice_number': ('text', 'Invoice Number', 'INV/2025/001'),
        'return_memo_number': ('text', 'Return Memo Number', 'RM/123456'),
        'deposit_slip_number': ('text', 'Deposit Slip Number', 'DS/123456'),
        'account_number': ('text', 'Account Number', '1234567890'),
        'micr_code': ('text', 'MICR Code', '110002001'),
        'ifsc_code': ('text', 'IFSC Code', 'SBIN0001234'),
        'pan': ('text', 'PAN Number', 'ABCDE1234F'),
        'aadhaar': ('text', 'Aadhaar Number', 'XXXX-XXXX-1234'),
        'notary_registration_no': ('text', 'Notary Registration No', 'NOT/12345/2020'),
        
        # Text fields - Names
        'name': ('text', 'Full Name', 'Enter full name'),
        'client_name': ('text', 'Client Name', 'Enter client name'),
        'advocate_name': ('text', 'Advocate Name', 'Enter advocate name'),
        'deponent_name': ('text', 'Deponent Name', 'Enter deponent name'),
        'petitioner_name': ('text', 'Petitioner Name', 'Enter petitioner name'),
        'respondent_name': ('text', 'Respondent Name', 'Enter respondent name'),
        'applicant_name': ('text', 'Applicant Name', 'Enter applicant name'),
        'plaintiff_name': ('text', 'Plaintiff Name', 'Enter plaintiff name'),
        'defendant_name': ('text', 'Defendant Name', 'Enter defendant name'),
        'landlord_name': ('text', 'Landlord Name', 'Enter landlord name'),
        'tenant_name': ('text', 'Tenant Name', 'Enter tenant name'),
        'lender_name': ('text', 'Lender Name', 'Enter lender name'),
        'borrower_name': ('text', 'Borrower Name', 'Enter borrower name'),
        'principal_name': ('text', 'Principal Name', 'Enter principal name'),
        'attorney_name': ('text', 'Attorney Name', 'Enter attorney name'),
        'drawer_name': ('text', 'Drawer Name', 'Enter drawer name'),
        'payee_name': ('text', 'Payee Name', 'Enter payee name'),
        'defamer_name': ('text', 'Defamer Name', 'Enter defamer name'),
        'complainant_name': ('text', 'Complainant Name', 'Enter complainant name'),
        'opposite_party_name': ('text', 'Opposite Party Name', 'Enter opposite party name'),
        'witness_1_name': ('text', 'Witness 1 Name', 'Enter witness name'),
        'witness_2_name': ('text', 'Witness 2 Name', 'Enter witness name'),
        'surety_1_name': ('text', 'Surety 1 Name', 'Enter surety name'),
        'surety_2_name': ('text', 'Surety 2 Name', 'Enter surety name'),
        'party_a_name': ('text', 'Party A Name', 'Enter party A name'),
        'party_b_name': ('text', 'Party B Name', 'Enter party B name'),
        'party_first_name': ('text', 'First Party Name', 'Enter first party name'),
        'party_second_name': ('text', 'Second Party Name', 'Enter second party name'),
        
        # Text fields - Parentage
        'parentage': ('text', 'Father\'s/Mother\'s Name', 'S/o or D/o'),
        'deponent_parentage': ('text', 'Deponent\'s Parentage', 'S/o or D/o'),
        'client_parentage': ('text', 'Client\'s Parentage', 'S/o or D/o'),
        'applicant_parentage': ('text', 'Applicant\'s Parentage', 'S/o or D/o'),
        'petitioner_parentage': ('text', 'Petitioner\'s Parentage', 'S/o or D/o'),
        'landlord_parentage': ('text', 'Landlord\'s Parentage', 'S/o or D/o'),
        'tenant_parentage': ('text', 'Tenant\'s Parentage', 'S/o or D/o'),
        'lender_parentage': ('text', 'Lender\'s Parentage', 'S/o or D/o'),
        'borrower_parentage': ('text', 'Borrower\'s Parentage', 'S/o or D/o'),
        'principal_parentage': ('text', 'Principal\'s Parentage', 'S/o or D/o'),
        'attorney_parentage': ('text', 'Attorney\'s Parentage', 'S/o or D/o'),
        'party_a_parentage': ('text', 'Party A Parentage', 'S/o or D/o'),
        'party_b_parentage': ('text', 'Party B Parentage', 'S/o or D/o'),
        'party_first_parentage': ('text', 'First Party Parentage', 'S/o or D/o'),
        'party_second_parentage': ('text', 'Second Party Parentage', 'S/o or D/o'),
        
        # Text fields - Places
        'place': ('text', 'Place', 'Enter place'),
        'verification_place': ('text', 'Verification Place', 'Enter place'),
        'filing_place': ('text', 'Filing Place', 'Enter place'),
        'notice_place': ('text', 'Notice Place', 'Enter place'),
        'execution_place': ('text', 'Execution Place', 'Enter place'),
        'agreement_place': ('text', 'Agreement Place', 'Enter place'),
        'jurisdiction_place': ('text', 'Jurisdiction Place', 'Enter city'),
        'arrest_place': ('text', 'Arrest Place', 'Enter place'),
        
        # Text fields - Court/Legal
        'court_name': ('text', 'Court Name', 'Enter court name'),
        'court_location': ('text', 'Court Location', 'Enter location'),
        'court_designation': ('text', 'Court Designation', 'Hon\'ble Judge'),
        'case_type': ('text', 'Case Type', 'Civil Suit/Criminal Case'),
        'case_title': ('text', 'Case Title', 'Enter case title'),
        'article_invoked': ('text', 'Article Invoked', '32 or 226'),
        'writ_type': ('text', 'Writ Type', 'mandamus/certiorari/prohibition'),
        'sections_charged': ('text', 'Sections Charged', 'Enter IPC/Act sections'),
        'limitation_article': ('text', 'Limitation Article', 'Enter article number'),
        
        # Text fields - Banks
        'bank_name': ('text', 'Bank Name', 'Enter bank name'),
        'bank_branch': ('text', 'Bank Branch', 'Enter branch name'),
        'presentation_bank': ('text', 'Presentation Bank', 'Enter bank name'),
        
        # Text fields - Others
        'subject_matter': ('text', 'Subject Matter', 'Enter subject matter'),
        'occupation': ('text', 'Occupation', 'Enter occupation'),
        'designation': ('text', 'Designation', 'Enter designation'),
        'city': ('text', 'City', 'Enter city'),
        'state': ('text', 'State', 'Enter state'),
        'police_station_name': ('text', 'Police Station Name', 'Enter PS name'),
        'jail_name': ('text', 'Jail Name', 'Enter jail name'),
        'platform_name': ('text', 'Platform Name', 'Enter platform/website name'),
        'issuing_authority': ('text', 'Issuing Authority', 'Enter authority name'),
        'impugned_document_type': ('text', 'Impugned Document Type', 'Order/Notification/Circular'),
        
        # Large text (textarea) - Legal Content
        'address': ('textarea', 'Full Address', 'Enter complete address...'),
        'facts': ('textarea', 'Facts', 'Enter detailed facts...'),
        'case_facts': ('textarea', 'Case Facts', 'Enter case facts...'),
        'facts_of_case': ('textarea', 'Facts of Case', 'Enter facts of case...'),
        'brief_facts': ('textarea', 'Brief Facts', 'Enter brief facts...'),
        'allegations': ('textarea', 'Allegations', 'Enter allegations...'),
        'demands': ('textarea', 'Demands', 'List your demands...'),
        'grounds': ('textarea', 'Grounds', 'State legal grounds...'),
        'prayer': ('textarea', 'Prayer', 'State relief sought...'),
        'objection': ('textarea', 'Objection', 'State objection details...'),
        'reply': ('textarea', 'Reply', 'Enter paragraph reply...'),
        'description': ('textarea', 'Description', 'Enter description...'),
        'details': ('textarea', 'Details', 'Enter details...'),
        'nature_of_allegations': ('textarea', 'Nature of Allegations', 'Describe allegations...'),
        'false_implication_reason': ('textarea', 'False Implication Reason', 'Explain why falsely implicated...'),
        'prima_facie_arguments': ('textarea', 'Prima Facie Arguments', 'Enter legal arguments...'),
        'weak_prosecution_reasons': ('textarea', 'Weak Prosecution Reasons', 'Explain weaknesses...'),
        'investigation_completion_facts': ('textarea', 'Investigation Completion Facts', 'Enter facts...'),
        'defamatory_content': ('textarea', 'Defamatory Content', 'Enter defamatory statement...'),
        'harm_description': ('textarea', 'Harm Description', 'Describe harm caused...'),
        'truth_of_matter': ('textarea', 'Truth of Matter', 'Explain the truth...'),
        'malicious_intent_evidence': ('textarea', 'Malicious Intent Evidence', 'Provide evidence...'),
        'deficiency_description': ('textarea', 'Deficiency Description', 'Describe deficiency...'),
        'product_service_description': ('textarea', 'Product/Service Description', 'Describe product/service...'),
        'impact_description': ('textarea', 'Impact Description', 'Describe impact...'),
        'dispute_background': ('textarea', 'Dispute Background', 'Enter dispute background...'),
        'agreed_facts': ('textarea', 'Agreed Facts', 'Enter agreed facts...'),
        'payment_terms': ('textarea', 'Payment Terms', 'Enter payment terms...'),
        'payment_schedule': ('textarea', 'Payment Schedule', 'Enter payment schedule...'),
        'repayment_terms': ('textarea', 'Repayment Terms', 'Enter repayment terms...'),
        'security_details': ('textarea', 'Security/Collateral Details', 'Enter security details...'),
        'scope_of_work': ('textarea', 'Scope of Work', 'Enter scope of work...'),
        'obligations_first_party': ('textarea', 'Obligations of First Party', 'Enter obligations...'),
        'obligations_second_party': ('textarea', 'Obligations of Second Party', 'Enter obligations...'),
        'purpose_of_affidavit': ('textarea', 'Purpose of Affidavit', 'Enter purpose...'),
        'poa_purpose': ('textarea', 'Power of Attorney Purpose', 'Enter purpose...'),
        'powers_granted': ('textarea', 'Powers Granted', 'List powers granted...'),
        'loan_purpose': ('textarea', 'Loan Purpose', 'Enter loan purpose...'),
        'premises_usage': ('textarea', 'Premises Usage', 'Enter usage purpose...'),
        'maintenance_terms': ('textarea', 'Maintenance Terms', 'Enter maintenance terms...'),
        'utilities_terms': ('textarea', 'Utilities Terms', 'Enter utilities terms...'),
        'additional_restrictions': ('textarea', 'Additional Restrictions', 'Enter restrictions...'),
        'case_brief_facts': ('textarea', 'Case Brief Facts', 'Enter brief facts...'),
        'locus_standi_grounds': ('textarea', 'Locus Standi Grounds', 'Enter grounds...'),
        'article_14_violation': ('textarea', 'Article 14 Violation', 'Explain violation...'),
        'article_19_violation': ('textarea', 'Article 19 Violation', 'Explain violation...'),
        'article_21_violation': ('textarea', 'Article 21 Violation', 'Explain violation...'),
        'natural_justice_hearing': ('textarea', 'Natural Justice - Hearing', 'Explain violation...'),
        'natural_justice_bias': ('textarea', 'Natural Justice - Bias', 'Explain bias...'),
        'arbitrariness_grounds': ('textarea', 'Arbitrariness Grounds', 'Explain arbitrariness...'),
        'statutory_violations': ('textarea', 'Statutory Violations', 'Enter violations...'),
        'procedural_irregularities': ('textarea', 'Procedural Irregularities', 'Enter irregularities...'),
        'jurisdiction_objection': ('textarea', 'Jurisdiction Objection', 'Enter objection...'),
        'cause_of_action_objection': ('textarea', 'Cause of Action Objection', 'Enter objection...'),
        'limitation_objection': ('textarea', 'Limitation Objection', 'Enter objection...'),
        'valuation_objection': ('textarea', 'Valuation Objection', 'Enter objection...'),
        'defendant_version_para_1': ('textarea', 'Defendant Version - Para 1', 'Enter paragraph...'),
        'defendant_version_para_2': ('textarea', 'Defendant Version - Para 2', 'Enter paragraph...'),
        'defendant_version_para_3': ('textarea', 'Defendant Version - Para 3', 'Enter paragraph...'),
        'para_1_reply': ('textarea', 'Reply to Para 1', 'Enter reply...'),
        'para_2_reply': ('textarea', 'Reply to Para 2', 'Enter reply...'),
        'para_3_reply': ('textarea', 'Reply to Para 3', 'Enter reply...'),
        'para_4_reply': ('textarea', 'Reply to Para 4', 'Enter reply...'),
        'para_5_reply': ('textarea', 'Reply to Para 5', 'Enter reply...'),
        'para_6_reply': ('textarea', 'Reply to Para 6', 'Enter reply...'),
        'counterclaim_facts': ('textarea', 'Counter-Claim Facts', 'Enter facts...'),
        'counterclaim_relief': ('textarea', 'Counter-Claim Relief', 'Enter relief sought...'),
        'case_synopsis': ('textarea', 'Case Synopsis', 'Enter case synopsis...'),
        'list_of_dates': ('textarea', 'List of Dates', 'Enter chronological dates...'),
        'impugned_order_contents': ('textarea', 'Impugned Order Contents', 'Enter order contents...'),
        'main_prayer': ('textarea', 'Main Prayer', 'Enter main prayer...'),
        'consequential_relief': ('textarea', 'Consequential Relief', 'Enter relief...'),
        'balance_of_convenience': ('textarea', 'Balance of Convenience', 'Explain balance...'),
        'delay_explanation': ('textarea', 'Delay Explanation', 'Explain delay...'),
        'no_alternative_remedy_reasons': ('textarea', 'No Alternative Remedy Reasons', 'Explain reasons...'),
        
        # Text fields converted to words
        'cheque_amount_words': ('text', 'Cheque Amount in Words', 'Fifty Thousand Only'),
        'loan_amount_words': ('text', 'Loan Amount in Words', 'One Lakh Only'),
        'settlement_amount_words': ('text', 'Settlement Amount in Words', 'One Lakh Only'),
        'compensation_amount_words': ('text', 'Compensation Amount in Words', 'Fifty Thousand Only'),
        'bail_amount_words': ('text', 'Bail Amount in Words', 'Fifty Thousand Only'),
        'monthly_rent_words': ('text', 'Monthly Rent in Words', 'Fifteen Thousand Only'),
        'contract_amount_words': ('text', 'Contract Amount in Words', 'Enter amount in words'),
        'total_amount_payable_words': ('text', 'Total Amount in Words', 'Enter amount in words'),
        'transaction_amount_words': ('text', 'Transaction Amount in Words', 'Enter amount in words'),
        'counterclaim_amount_words': ('text', 'Counter-Claim Amount in Words', 'Enter amount in words'),
        
        # Select/Dropdown fields
        'bail_type': ('select', 'Bail Type', 'anticipatory/regular/interim'),
        'arrest_status': ('select', 'Arrest Status', 'arrested/anticipatory'),
        'employment_status': ('select', 'Employment Status', 'employed/business/student'),
        'investigation_stage': ('select', 'Investigation Stage', 'complete/almost_complete/ongoing'),
        'offence_type': ('select', 'Offence Type', 'bailable/non-bailable'),
        'cheque_purpose_category': ('select', 'Cheque Purpose Category', 'debt/business/advance'),
        'payment_method': ('select', 'Payment Method', 'cash/cheque/online'),
        'transaction_nature': ('select', 'Transaction Nature', 'goods/services'),
        'complaint_jurisdiction': ('select', 'Complaint Jurisdiction', 'district/state/national'),
        'dishonour_reason': ('select', 'Dishonour Reason', 'Insufficient Funds/Account Closed/Payment Stopped'),
        'defamation_medium': ('select', 'Defamation Medium', 'newspaper/social_media/oral/letter'),
        'client_party_type': ('select', 'Client Party Type', 'Plaintiff/Defendant/Petitioner/Respondent'),
        'opponent_party_type': ('select', 'Opponent Party Type', 'Plaintiff/Defendant/Petitioner/Respondent'),
        'payment_mode': ('select', 'Payment Mode', 'cash/cheque/bank_transfer/upi'),
        'payment_frequency': ('select', 'Payment Frequency', 'monthly/quarterly/annually'),
        'interest_calculation_basis': ('select', 'Interest Calculation Basis', 'simple/compound/reducing'),
        'disbursement_mode': ('select', 'Disbursement Mode', 'cash/cheque/bank_transfer'),
        'repayment_mode': ('select', 'Repayment Mode', 'cash/cheque/bank_transfer/emi'),
        'rent_due_date': ('select', 'Rent Due Date', '1st/5th/10th of month'),
        
        # Boolean/Checkbox fields
        'fir_details': ('checkbox', 'FIR Details Available', 'Yes/No'),
        'co_accused_bail': ('checkbox', 'Co-Accused Bail', 'Yes/No'),
        'medical_grounds': ('checkbox', 'Medical Grounds', 'Yes/No'),
        'settlement_details': ('checkbox', 'Settlement Details', 'Yes/No'),
        'online_defamation': ('checkbox', 'Online Defamation', 'Yes/No'),
        'unfair_trade_practice': ('checkbox', 'Unfair Trade Practice', 'Yes/No'),
        'public_interest': ('checkbox', 'Public Interest', 'Yes/No'),
        'libel': ('checkbox', 'Libel (Written)', 'Yes/No'),
        'slander': ('checkbox', 'Slander (Oral)', 'Yes/No'),
        'arbitration_clause': ('checkbox', 'Arbitration Clause', 'Yes/No'),
        'res_judicata': ('checkbox', 'Res Judicata', 'Yes/No'),
        'counterclaim': ('checkbox', 'Counter-Claim', 'Yes/No'),
        'court_case_details': ('checkbox', 'Court Case Details', 'Yes/No'),
        'property_settlement': ('checkbox', 'Property Settlement', 'Yes/No'),
        
        # Auto-generate
        'summary': ('auto-generate', 'AI Summary (Optional)', 'Leave empty for AI generation'),
    }
    
    # Check exact match first
    if field_lower in exact_patterns:
        ftype, desc, placeholder = exact_patterns[field_lower]
        return {'type': ftype, 'description': desc, 'placeholder': placeholder}
    
    # ========== PATTERN MATCHING FOR COMPOUND FIELDS ==========
    
    # Numbered fields (respondent_1_name, witness_2_address, etc.)
    numbered_match = re.match(r'(.+?)_(\d+)_(.+)', field_name)
    if numbered_match:
        prefix, num, suffix = numbered_match.groups()
        suffix_lower = suffix.lower()
        
        if suffix_lower == 'name':
            return {
                'type': 'text',
                'description': f'{prefix.replace("_", " ").title()} {num} Name',
                'placeholder': f'Enter {prefix} {num} name'
            }
        elif suffix_lower == 'address':
            return {
                'type': 'textarea',
                'description': f'{prefix.replace("_", " ").title()} {num} Address',
                'placeholder': f'Enter {prefix} {num} address'
            }
        elif suffix_lower == 'contact':
            return {
                'type': 'tel',
                'description': f'{prefix.replace("_", " ").title()} {num} Contact',
                'placeholder': '+91-XXXXXXXXXX'
            }
        elif suffix_lower == 'email':
            return {
                'type': 'email',
                'description': f'{prefix.replace("_", " ").title()} {num} Email',
                'placeholder': f'{prefix}{num}@example.com'
            }
        elif suffix_lower in ['designation', 'occupation', 'relation']:
            return {
                'type': 'text',
                'description': f'{prefix.replace("_", " ").title()} {num} {suffix.title()}',
                'placeholder': f'Enter {suffix}'
            }
        elif suffix_lower == 'property':
            return {
                'type': 'textarea',
                'description': f'{prefix.replace("_", " ").title()} {num} Property',
                'placeholder': 'Enter property details'
            }
    
    # Address fields (line1, line2, city, state, pincode)
    if '_address_line' in field_lower:
        return {
            'type': 'text',
            'description': field_name.replace('_', ' ').title(),
            'placeholder': 'Enter address line'
        }
    if field_lower.endswith('_city'):
        return {'type': 'text', 'description': f'{field_name[:-5].replace("_", " ").title()} City', 'placeholder': 'Enter city'}
    if field_lower.endswith('_state'):
        return {'type': 'text', 'description': f'{field_name[:-6].replace("_", " ").title()} State', 'placeholder': 'Enter state'}
    if field_lower.endswith('_pincode'):
        return {'type': 'number', 'description': f'{field_name[:-8].replace("_", " ").title()} PIN Code', 'placeholder': '110001'}
    
    # Partial matches for common suffixes
    if 'date' in field_lower:
        return {'type': 'date', 'description': field_name.replace('_', ' ').title(), 'placeholder': 'YYYY-MM-DD'}
    if 'email' in field_lower:
        return {'type': 'email', 'description': field_name.replace('_', ' ').title(), 'placeholder': 'email@example.com'}
    if 'phone' in field_lower or 'mobile' in field_lower or 'contact' in field_lower:
        return {'type': 'tel', 'description': field_name.replace('_', ' ').title(), 'placeholder': '+91-XXXXXXXXXX'}
    if 'amount' in field_lower or 'rent' in field_lower or 'deposit' in field_lower or 'fee' in field_lower:
        return {'type': 'number', 'description': field_name.replace('_', ' ').title(), 'placeholder': '10000'}
    if 'age' in field_lower:
        return {'type': 'number', 'description': field_name.replace('_', ' ').title(), 'placeholder': '30'}
    if 'address' in field_lower:
        return {'type': 'textarea', 'description': field_name.replace('_', ' ').title(), 'placeholder': 'Enter complete address...'}
    if 'number' in field_lower or 'no' in field_lower:
        return {'type': 'text', 'description': field_name.replace('_', ' ').title(), 'placeholder': 'Enter number'}
    if 'name' in field_lower:
        return {'type': 'text', 'description': field_name.replace('_', ' ').title(), 'placeholder': 'Enter name'}
    if 'parentage' in field_lower:
        return {'type': 'text', 'description': field_name.replace('_', ' ').title(), 'placeholder': 'S/o or D/o'}
    if 'place' in field_lower or 'location' in field_lower:
        return {'type': 'text', 'description': field_name.replace('_', ' ').title(), 'placeholder': 'Enter place'}
    
    # Large text patterns
    if any(keyword in field_lower for keyword in ['description', 'details', 'facts', 'grounds', 'reason', 'explanation', 
                                                    'allegations', 'objection', 'reply', 'statement', 'submission', 
                                                    'arguments', 'violation', 'version', 'para_', 'prayer', 'relief',
                                                    'evidence', 'terms', 'conditions', 'clause', 'provisions',
                                                    'background', 'circumstances', 'observations', 'findings']):
        return {
            'type': 'textarea',
            'description': field_name.replace('_', ' ').title(),
            'placeholder': f'Enter {field_name.replace("_", " ").lower()}...'
        }
    
    # Default fallback
    return {
        'type': 'text',
        'description': field_name.replace('_', ' ').title(),
        'placeholder': f'Enter {field_name.replace("_", " ").lower()}'
    }


def get_template_metadata(template_name: str) -> TemplateInfo:
    """Get metadata for a template."""
    if template_name in TEMPLATE_METADATA:
        meta = TEMPLATE_METADATA[template_name]
        return TemplateInfo(name=template_name, **meta)
    
    # Fallback
    display_name = template_name.replace('.j2', '').replace('_', ' ').title()
    return TemplateInfo(
        name=template_name,
        display_name=display_name,
        description=f'Generate a {display_name.lower()} document',
        category='General',
        icon='📄'
    )

# ============================================================================
# API ENDPOINTS
# ============================================================================

@router.get(
    "/generate-document/templates",
    response_model=TemplateListResponse,
    summary="📋 List All Templates",
    description="Get list of all lawyer-specific legal document templates",
    tags=["Document Generation"]
)
async def list_templates():
    """List all available legal document templates."""
    try:
        templates = get_available_templates()
        
        if not templates:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No templates found"
            )
        
        logger.info(f"📋 Returning {len(templates)} templates")
        
        return TemplateListResponse(
            available_templates=templates,
            total_count=len(templates)
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error listing templates: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not retrieve templates"
        )


@router.get(
    "/generate-document/templates/{template_name}/schema",
    response_model=TemplateSchemaResponse,
    summary="📝 Get Template Schema",
    description="Get field requirements for dynamic form generation",
    tags=["Document Generation"]
)
async def get_template_schema(
    template_name: str = FastAPIPath(..., description="Template filename", examples=["vakalatnama.j2"])
):
    """Get field schema for a template to build dynamic forms."""
    try:
        if not jinja_env:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Document service not configured"
            )
        
        # Get template variables
        variables = get_template_variables(template_name)
        
        if variables is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Template '{template_name}' not found"
            )
        
        # Build field schemas
        fields = []
        supports_ai = False
        
        for var in sorted(variables):
            metadata = infer_field_metadata(var)
            
            field = FieldSchema(
                name=var,
                required=metadata['type'] != 'auto-generate',
                field_type=metadata['type'],
                description=metadata['description'],
                placeholder=metadata['placeholder']
            )
            
            if metadata['type'] == 'auto-generate':
                supports_ai = True
            
            fields.append(field)
        
        logger.info(f"📝 Schema for '{template_name}': {len(fields)} fields")
        
        return TemplateSchemaResponse(
            template_name=template_name,
            required_fields=fields,
            total_fields=len(fields),
            supports_auto_generation=supports_ai
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error getting schema: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not retrieve schema for '{template_name}'"
        )


@router.get(
    "/generate-document/templates/{template_name}/info",
    response_model=TemplateDetailResponse,
    summary="ℹ️ Get Template Details",
    description="Get complete template information including metadata and schema",
    tags=["Document Generation"]
)
async def get_template_info(
    template_name: str = FastAPIPath(..., description="Template filename", examples=["cheque_bounce_notice.j2"])
):
    """Get complete template details (metadata + schema)."""
    try:
        schema = await get_template_schema(template_name)
        info = get_template_metadata(template_name)
        
        return TemplateDetailResponse(
            template_info=info,
            schema=schema
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Error getting template info: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not retrieve info for '{template_name}'"
        )


@router.post(
    "/generate-document",
    response_model=DocGenResponse,
    summary="✨ Generate Document",
    description="Generate a legal document from template with AI auto-generation support",
    tags=["Document Generation"]
)
async def generate_doc(request: DocGenRequest):
    """
    Generate a legal document from template.
    
    - Validates template and data
    - Processes AI auto-generation if requested
    - Returns generated document content
    """
    logger.info(f"📨 Generating '{request.template_name}' with {len(request.data)} fields")
    
    try:
        # Track AI-generated fields
        ai_fields = []
        if request.data.get("summary") in ["auto-generate", "", None]:
            ai_fields.append("summary")
        
        # Generate document
        result = await generate_document(request.template_name, request.data)
        
        # Check for errors
        if result.startswith("Error:"):
            logger.error(f"❌ Generation failed: {result}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=result.replace("Error: ", "")
            )
        
        logger.info(f"✅ Document generated ({len(result)} chars)")
        
        return DocGenResponse(
            document_content=result,
            template_used=request.template_name,
            fields_populated=len(request.data),
            ai_generated_fields=ai_fields
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ Generation error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal error during document generation"
        )